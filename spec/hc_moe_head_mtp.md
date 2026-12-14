# Qwen4-35B-A3B (qwen4_moe_text): hyper-connections, MoE, embedding/head, MTP

This spec is derived only from the vLLM reference source unpacked at
`scratchpad/dgx/ref` (abbreviated `ref/`). Paths below are relative to `ref/` unless they
start with `src/` (the older copy under `scratchpad/dgx/src`).

Notes on the sources:
- `ref/models/qwen4_exp/nvidia/model.py` already contains the local baseline additions (baselines/vllm/patches)
  (`_QPERF_EMPTY_SLOTS`, lines 183-187 and 650-665; `aux_hidden_states`, lines 691-720 and
  803-804). They are ignored here. Apart from those blocks, `src/qwen4_exp/nvidia/model.py`
  is identical (checked with diff). Line numbers cited are for the `ref/` copy.
- Some facts live in vLLM files that are not in the local tree: the CUDA `topk_softmax`
  kernel, `FusedMoE`, `Qwen3MoeMLP`, `LogitsProcessor`, `fused_pre_fc_norms_split`. Any
  claim that depends on them is marked **[NOT LOCAL]**.
- Model constants used in this spec: H = 2048, HC = 4, R (hc_lowrank) = 256, E = 256 experts,
  top-k = 8, I_moe = 512, I_shared = 512, V = 248320. No config.json or
  generation_config.json is available locally, so `rms_norm_eps`, `norm_topk_prob`,
  `hidden_act`, `tie_word_embeddings`, `ple_layer_ids` and `layer_types` must be read from the
  checkpoint config. eps is written ε throughout.

Notation: `bf16(x)` means round to bfloat16 (round-to-nearest-even, which is what Triton,
CuTe and torch casts do). All "fp32" arithmetic is IEEE float32. The per-token hidden state is
the multi-stream tensor `S ∈ bf16[HC*H] = [8192]`, with HC outer and H inner: stream s
occupies elements `[s*H, (s+1)*H)` (`common/hyperconnection.py:14-16`,
`nvidia/hyperconnection.py:11-12`). `S[s]` means stream s.

---------------------------------------------------------------------------------------------

## 1. Hyper-connections (GatedResidual, hc_per_branch_norm = True)

### 1.1 Parameters of one HC module

Each decoder layer has two modules, `attn_hyper_connection` and `mlp_hyper_connection`
(`nvidia/model.py:358-373`). The model also has one final `hyper_connection_mixer` with
`use_combine=False` (`nvidia/model.py:564-580`). All are built with `hc_per_branch_norm=True`
and bf16 parameters (`nvidia/model.py:358-365`, `566-573`).

| checkpoint tensor | shape | role |
|---|---|---|
| `*.hc_norm.weight` | [HC*H] = [8192] | grouped Gemma RMSNorm affine, a separate weight for every element (`common/hyperconnection.py:171-182`, `nvidia/hyperconnection.py:92-103`) |
| `*.input_mix_weight_down.weight` | [R, HC*H] = [256, 8192] | low-rank down projection |
| `*.block_inject_weight.weight` | [HC, HC*H] = [4, 8192] | injection logits (only when use_combine) |
| `*.input_mix_weight_up.weight` | [HC*H, R] = [8192, 256] | up projection to per-element gate logits |

At load time, for the per-layer modules only, down and inject are packed into one matrix
`W_di = [W_down (256 rows); W_inj (4 rows); 12 zero padding rows]` of shape [272, 8192]
(`nvidia/model.py:164-179`; `nvidia/hyperconnection.py:108-120`, where
pad = (-(256+4)) % 16 = 12). This is only a GEMM-packing convenience. Rows 0..255 give the
low-rank output and rows 256..259 give the 4 injection logits (`hyperconnection.py:209-212`).

For the final mixer, `hyper_connection_mixer.block_inject_weight` is dropped at load
(`nvidia/model.py:824-831`), and down stays a separate `ReplicatedLinear`
(`nvidia/hyperconnection.py:131-141`). The mapper key
`hyper_connection.input_mix_weight_down.weight` does not match the substring
`hyper_connection_mixer.input_mix_weight_down.weight`, so the final mixer's down projection
is not merged.

### 1.2 Primitive ops: exact served (fused-kernel) arithmetic

All the ops below take one token row. GEMMs accumulate in fp32 and store bf16, except where
noted.

**(a) Grouped Gemma RMSNorm**, `grouped_gemma_rmsnorm` (`nvidia/ops/hc.py:25-91`). For each
stream s, with x = fp32(S[s]) ∈ R^H:
```
r      = rsqrt( sum(x*x) / H + ε )          # fp32, per stream (GROUP_DIM = H)
y      = x * r
y      = y + y * fp32(w[s*H : (s+1)*H])     # Gemma (1 + w), written as an FMA (hc.py:59-61)
xn[s]  = bf16(y)                            # output buffer has x.dtype = bf16 (hc.py:78)
```
The weight is indexed per element of the full [8192] layout, because W_SHARED is false: the
weight has 8192 elements (`hc.py:48-50`, `87`).

**(b) Down projection + SiLU + injection logits**, `_down_and_inject`
(`nvidia/hyperconnection.py:182-212`):
```
d      = bf16( xn_flat · W_down^T )          # [256], fp32 accumulation, rounded to bf16
low    = bf16( silu( fp32(d) / HC ) )        # silu(z) = z * sigmoid(z), in fp32
ι      = bf16( xn_flat · W_inj^T )           # [4] injection logits (combine modules only)
```
Every dispatch path in this group has the same rounding boundaries:
- unfused: Linear (bf16 out) followed by `hc_silu` (`hc.py:94-135`: loads bf16, `/HC` in
  fp32, `x*sigmoid(x)`, stores bf16);
- CuTe DSL `hc_down_silu` for 1 <= M <= 48, SM90+
  (`ops/cute_dsl/hc_down_silu.py:5-10`, `_hc_down_silu_fma.py:326-331`,
  `_hc_down_silu_mma.py:527-532`): `x_bf16 = bf16(acc)`, then `z = fp32(x_bf16) * (1/hc)`,
  `bf16(z*sigmoid(z))`. The injection columns are `bf16(acc)`.

Exception: on SM100 only, `hc_down_silu_sm100` (M >= 20 for (H=2048, R=256),
`hc.py:204-207`) applies SiLU to the fp32 accumulator **without** the intermediate bf16
rounding (`hc.py:228-233`). SM100 means `is_device_capability_family(100)`. GB10 / DGX Spark
(sm_121) is family 120 (`router/gate_linear.py:150-152` says so explicitly), so this path
does not run on the DGX, and the rounding above applies there.

For the final mixer (use_combine=False), `low = hc_silu(bf16(xn · W_down^T))` and there is no
ι (`hyperconnection.py:186-187`).

**(c) Up projection + sigmoid gate + mean over streams.** Generic path on GB10:
`gate = Linear(low)` (bf16 out), then `hc_gate_mix` (`hyperconnection.py:239-240`,
`hc.py:138-198`):
```
g        = bf16( low · W_up^T )                       # [8192], rounded to bf16
acc      = 0 (fp32)
for s in 0,1,2,3 (in this order):                     # hc.py:164-168
    acc += sigmoid(fp32(g[s*H + j])) * fp32(xn[s*H + j])
u[j]     = bf16( acc / HC )                           # block input, [H]  (hc.py:169-173)
```
Dispatch variants (`hyperconnection.py:214-240`):
- SM100: `hc_up_gate_mix_small_m` (M <= 32) or tcgen05 kernel. The gate stays fp32 and is
  **not** rounded to bf16 before the sigmoid (`hc.py:347-351`; small_m epilogue in
  `ops/cute_dsl/hc_up_gate_mix_small_m.py:200-210` uses the raw fp32 accumulator, with an
  approximate reciprocal/exp sigmoid).
- Exactly SM90: small_m kernel for M <= 16 (fp32 gate); Triton kernel for M >= 512. The
  Triton kernel rounds the gate to bf16 like F.linear and accumulates with
  `fma(g3,x3,fma(g2,x2,fma(g1,x1,g0*x0)))/HC` (`hc.py:295-310`), which is the same order as
  the generic kernel up to FMA contraction.
- **GB10 (sm_121)**: neither `is_device_capability_family(100)` nor
  `is_device_capability(90)` holds, so it always takes the generic path above.

**(d) Combine**, `hc_combine` (`hc.py:402-513`), used standalone only for PLE, deepstack and
PP boundaries. The fused form `hc_combine_norm` (`hc.py:516-649`) does the combine and then
(a) on the result. With S = residual (bf16), B = pending block output, ι = injection logits
of the module whose mix fed that block:
```
B32 = fp32(B)                                             # plain tensor block output
# or, if B is GatedSharedMoEOutput(routed, shared, shared_gate):    (hc.py:571-577)
B32 = fp32(routed) + sigmoid(fp32(shared_gate)) * fp32(shared)      # fp32, no bf16 rounding
if ι is not None:
    a[s] = 2 * sigmoid( fp32(ι[s]) / HC )                           # hc.py:578-580
    S'[s] = bf16( fp32(S[s]) + B32 * a[s] )                         # hc.py:583
else:                                                               # unit-weight combine
    S'[s] = bf16( fp32(S[s]) + B32 )
```
The order of operations inside the fp32 expression is: `(B32 * a[s])`, then add to the
residual. `hc_combine_norm` rounds S' to bf16 **before** computing the RMS norm (`hc.py:581-590`:
`out = bf16(...)`, then `out = fp32(out)`, `sum_sq`, `rrms`), and then applies
`y = out*rrms; y += y*w` and stores `xn = bf16(y)` (`hc.py:596-598`). This is bit-identical
to running `hc_combine` and then `grouped_gemma_rmsnorm`.

### 1.3 The three composite operations

```
mix(S):                          # nvidia/hyperconnection.py:242-255
    xn        = GroupedGemmaRMSNorm(S)            # (a)
    low, ι    = DownSiluInject(xn)                 # (b)
    u         = UpGateMix(low, xn)                 # (c)
    return S, u, ι                                 # S unchanged; u = block input [H]; ι [4]

combine_and_mix(S, B_prev, ι_prev):              # nvidia/hyperconnection.py:257-282
    S', xn    = CombineNorm(S, B_prev, ι_prev)     # (d) fused with (a)
    low, ι    = DownSiluInject(xn)
    u         = UpGateMix(low, xn)
    return S', u, ι

combine(S, B, ι) = Combine(S, B, ι)               # nvidia/hyperconnection.py:284-290
```
Key semantic point: **ι is computed from the normalized input of the module that produced
the block input**, and it is applied to that block's output. ι from `attn_hc.mix` weights
the attention output. ι from `mlp_hc.mix` weights the MoE output. This matches the torch
reference, where `combine` uses the same module's `hyper_input_normed`
(`common/hyperconnection.py:234-252`). The NVIDIA variant just carries ι to the next HC
boundary ("delays each HC combine to the following HC mix boundary",
`nvidia/hyperconnection.py:6-8`). The combine kernel uses no weight of the module that
executes it, only `hc_count`.

Torch reference (`common/hyperconnection.py:213-252`), for comparison: it computes
`linear(...)/hc_count`, silu, sigmoid, the gated mean and the injection in the tensor dtype
(bf16 ops), and returns `mixed.to(dtype)`. **The fused kernels differ:** they do the
`/HC`, silu, sigmoid, 4-stream accumulation and `2*sigmoid(ι/HC)*B + S` in fp32, with bf16
rounding only at the points listed in 1.2. Implement the fused behaviour.

### 1.4 Initial 4-stream state

```
e      = embed_tokens[token_id]                   # bf16 [H], plain lookup, no scaling
S0     = concat(e, e, e, e)                       # bf16 [4H]; every stream = e
```
(`nvidia/model.py:644-681`: `hidden_states = torch.cat([hidden_states] * hc_count, dim=-1)`.)
There is no embedding scale or embedding norm (`embed_input_ids` = `self.embed_tokens(ids)`,
`model.py:616-617`).

### 1.5 Per-layer flow with delayed combine (served schedule)

State carried between layers: `(S, B_pending, ι_pending)`, with B_pending = None for the
first layer (`model.py:687-689`). Decoder layer l (`model.py:375-448`):
```
if layer l has PLE:                                   # model.py:389-405
    if B_pending is not None: S = combine(S, B_pending, ι_pending); B_pending = ι_pending = None
    S = PLE(S, ...)                                   # adds to multi-stream state (out of scope)
if B_pending is not None:
    S, u_a, ι_a = attn_hc.combine_and_mix(S, B_pending, ι_pending)   # model.py:408-411
else:
    S, u_a, ι_a = attn_hc.mix(S)                                      # model.py:413
a              = Attention_l(u_a)                     # GDN (linear_attention) or QSA, bf16 [H]
S, u_m, ι_m    = mlp_hc.combine_and_mix(S, a, ι_a)    # model.py:431-433
B              = MoE_l(u_m)                           # Tensor or GatedSharedMoEOutput
return S, B, ι_m                                      # model.py:448 -> next layer's pending
```
After the last layer (`model.py:772-778`):
```
S_final, h, _  = hyper_connection_mixer.combine_and_mix(S, B_last, ι_m_last)
```
- `S_final` (bf16 [4H]) is the fully materialized multi-stream state after the last MoE
  combine. This is the tensor captured for MTP (`model.py:797-802`).
- `h` (bf16 [H]) = `mix` of the final mixer applied to S_final. It is the sampled hidden
  state. The final mixer has no ι output (use_combine=False).

Deepstack (multimodal only) and PP boundaries force a materializing `combine` with the
pending HC module (`model.py:737-770`). They are irrelevant for a text-only single-stage
engine.

Equivalent non-delayed formulation (mathematically identical, same roundings):
```
S0 = [e;e;e;e]
for l: (u_a, ι_a) = attn_mix_l(S); S = combine(S, Attn(u_a), ι_a)
       (u_m, ι_m) = mlp_mix_l(S);  S = combine(S, MoE(u_m), ι_m)
h = final_mixer_mix(S)
```
Rounding is the same because CombineNorm rounds S' before the norm (1.2(d)).

---------------------------------------------------------------------------------------------

## 2. MoE block (Qwen4ExpSparseMoeBlock -> Qwen3NextSparseMoeBlock)

Input `u` = bf16 [H] (the mlp_hc block input). Parameters:

| tensor | shape | notes |
|---|---|---|
| `mlp.gate.weight` | [256, 2048] | router (GateLinear, `qwen3_next.py:210-215`), no bias |
| `mlp.experts.gate_up_proj` | [256, 1024, 2048] | per expert [2I, H]; **rows 0..511 = gate (w1), rows 512..1023 = up (w3)** |
| `mlp.experts.down_proj` | [256, 2048, 512] | per expert [H, I] (out, in) |
| `mlp.shared_expert.{gate_proj,up_proj}` or fused `gate_up_proj` | [512,2048] each / [1024,2048] | gate first, then up (`qwen3_next.py:674-677`) |
| `mlp.shared_expert.down_proj` | [2048, 512] | |
| `mlp.shared_expert_gate.weight` | [1, 2048] | no bias (`qwen3_next.py:217-223`) |

The gate/up order for the fused routed tensor is stated in `nvidia/mega_moe.py:242-249`:
"Fused [E, N, K] BF16 experts; gate rows precede up rows", then
`zip(("w1","w3"), tensor[e].chunk(2))`. **[NOT LOCAL]** The generic FusedMoE loader is not in
the tree. The HF convention (`gate, up = linear(x, gate_up_proj[e]).chunk(2)`) agrees with
the order above.

### 2.1 Router
- Router selection: `FusedMoEFactory(..., gate=GateLinear, top_k=num_experts_per_tok,
  renormalize=getattr(config,"norm_topk_prob", True))` (`qwen3_next.py:243-265`). No
  `scoring_func`, grouped top-k, bias or `routed_scaling_factor` is passed, so
  `create_fused_moe_router` uses its defaults (`scoring_func="softmax"`,
  `routed_scaling_factor=1.0`, `router_factory.py:42-70`) and falls through to
  `FusedTopKRouter` (`router_factory.py:84`). This holds assuming FusedMoEFactory forwards
  the defaults **[NOT LOCAL]**.
- **norm_topk_prob**: the code default is **True** when the config omits it
  (`qwen3_next.py:252`; MegaMoE reads `config.norm_topk_prob` directly,
  `mega_moe.py:340`). Check the checkpoint config. Qwen3-Next/3.5 configs set it to true.
- Logits: `logits = u · W_gate^T`, with fp32 accumulation. Output dtype is ambiguous:
  `GateLinear` is built with `out_dtype=None` (`qwen3_next.py:210-215`). On GB10 the
  specialized tiers are disabled (`gate_linear.py:79-92`, `150-152`). If something calls
  `set_out_dtype(torch.float32)` (the docstring says the "only caller" does so during
  construction, `gate_linear.py:413-414`, **[NOT LOCAL]**), the logits are fp32 via
  `torch.mm(x, W.T, out_dtype=fp32)` (`gate_linear.py:378-384`). Otherwise they are
  `bf16(F.linear)` (`gate_linear.py:386-401`). **AMBIGUITY**: bf16-rounded or fp32 router
  logits. Recommendation: keep fp32 logits. A bf16 rounding only matters for near-ties.
- Top-k: `fused_topk` → `ops.topk_softmax(topk_weights fp32 [M,8], topk_ids int32, ...,
  gating_output, renormalize)` (`fused_topk_router.py:20-36`, `160-207`; weights buffer is
  fp32 at line 172-174). Semantics of the CUDA kernel **[NOT LOCAL, upstream
  csrc/moe/topk_softmax_kernels.cu]**:
  1. p = softmax(fp32(logits)) over all 256 experts (max-subtracted, fp32).
  2. Take the top 8 by repeated argmax over p. Tie-break: on equal values the **lower expert
     index** wins. The output order is descending p.
  3. If renormalize: w_k = p_k / Σ_{j in top8} p_j (fp32).
  4. Otherwise w_k = p_k.
  Selecting on softmax probabilities is equivalent to selecting on logits (monotone).
- Padding rows can be masked (`is_padding`, `fused_topk_router.py:33`). Real tokens are not
  affected.

### 2.2 Expert MLP (routed)
For each selected expert e = id_k:
```
z     = u · W_gu[e]^T                      # [1024]
g, v  = z[0:512], z[512:1024]              # gate, up
a     = silu(g) * v                        # [512]
y_e   = a · W_down[e]^T                    # W_down[e] is [2048, 512] -> y_e in R^2048
routed = Σ_k w_k * y_{id_k}                # w_k fp32 router weights
```
Intermediate roundings inside the fused MoE kernel (bf16 after GEMM1 and after silu*up,
routed weight applied in the GEMM2 epilogue or the final sum, bf16 output) are
**[NOT LOCAL]** and backend-dependent (Triton fused_moe, CUTLASS, FlashInfer). Recommended:
`bf16(z)`, then `a = bf16(silu(fp32 g) * fp32 v)`, then fp32 accumulation for GEMM2, then
`Σ_k w_k·y` in fp32, then `routed = bf16(.)`.

### 2.3 Shared expert and how it is summed
Shared MLP (`Qwen3MoeMLP` with `expert_gate=shared_expert_gate`, `qwen3_next.py:231-241`):
```
z_s    = u · W_sgu^T ; g_s, v_s = z_s[0:512], z_s[512:1024]
shared = (silu(g_s) * v_s) · W_sdown^T         # [2048]
γ      = u · W_sgate^T                          # [1] gate logit
```
There are two served variants:

**(i) TP=1, EP=1, no SP/DP/ubatching (`defer_shared_add`, `nvidia/model.py:218-232`)**,
which is the single-GPU case. `_ungated_shared_expert` returns `shared` (bf16, ungated) and
`γ` (bf16 [M,1]) (`model.py:234-242`). The block returns
`GatedSharedMoEOutput(routed, shared, shared_gate=γ)` (`model.py:265-268`). The sum happens
inside the next HC combine in fp32 with no intermediate bf16 rounding (`hc.py:13-20`,
`439-445`, `571-577`):
```
B32 = fp32(routed) + sigmoid(fp32(γ)) * fp32(shared)
```
then `S'[s] = bf16(S[s] + B32 * 2σ(ι_m[s]/4))`.

**(ii) Otherwise (e.g. TP=2 across the two DGX nodes)**: `super().forward`
(`model.py:249-250` → `qwen3_next.py:272-302`). The shared expert runs inside FusedMoE
(`shared_experts=self.shared_expert`, `qwen3_next.py:243-246`), and `Qwen3MoeMLP` applies
`sigmoid(expert_gate(x)) * out` in bf16 **[NOT LOCAL]**. The MoE output is the bf16 sum
`routed + gated_shared` (after the TP all-reduce), passed to combine as a plain Tensor. The
math is the same, with two extra bf16 roundings: the gated shared product, and the sum.

Pinned behaviour for a new single-GPU engine: variant (i).

---------------------------------------------------------------------------------------------

## 3. Embedding, start and end of the forward, logits

- `embed_tokens.weight` [248320, 2048] bf16; `VocabParallelEmbedding` lookup
  (`model.py:534-540`, `616-617`). There is no scaling.
- Start: `S0 = cat([e]*4)` (`model.py:681`). Then the layers, as in 1.5. Prefetches for PLE
  layers (`model.py:698-727`) are side effects only.
- End: `S_final, h = hyper_connection_mixer.combine_and_mix(S, B_last, ι_last)`
  (`model.py:776-778`). **There is no extra final RMSNorm.** The model has no `self.norm`
  (searching for `norm` in `nvidia/model.py` finds none outside HC/PLE/MM). The final
  mixer's grouped Gemma RMSNorm (with its gated mean) plays that role. `h` is returned as the
  sample hidden state (`model.py:805`).
- Logits: `compute_logits(h) = logits_processor(lm_head, h)` (`model.py:1072-1073`).
  `lm_head` is a separate `ParallelLMHead(V, H)` with weight `lm_head.weight` [248320, 2048]
  (`model.py:893-901`). The main model has no tie logic. `LogitsProcessor(vocab_size)` is
  built with default scale and no soft-cap (`model.py:902`), so `logits = h · W_lm^T`.
  The logits dtype and the fp32 upcast in the sampler are **[NOT LOCAL]**. Recommended:
  fp32 accumulation, then bf16 logits (vLLM default), then fp32 for sampling.
- `generation_config.json` defaults (temperature, top_p, top_k...) are **not visible**
  anywhere in the local tree. Read them from the checkpoint.

---------------------------------------------------------------------------------------------

## 4. MTP head (Qwen4ExpMTP, `nvidia/mtp.py`)

### 4.1 Weights
- `mtp.fc_embedding.weight` [2048, 2048] and `mtp.fc_hidden.weight` [2048, 2048], no bias
  (`mtp.py:235-252`).
- `mtp.pre_fc_norm_embedding.weight` [2048] and `mtp.pre_fc_norm_hidden.weight` [8192].
  Both are `GemmaRMSNorm` (`mtp.py:270-275`).
- `mtp.layers.0.*`: one `Qwen4ExpDecoderLayer` with `layer_type="qwen_sparse_attention"`
  (QSA, full attention with the sparse indexer when `indexer_n_heads` is set;
  `mtp.py:253-261`; `model.py:105`, `322-344`), MoE, and attn/mlp HC.
  `mtp_num_hidden_layers` defaults to 1 (`mtp.py:198`). The vLLM layer index is
  `num_hidden_layers + 0` (`mtp.py:197`, `257`).
- `mtp.hyper_connection_mixer.*`: final mixer, use_combine=False. Its `block_inject_weight`
  is dropped (`mtp.py:285-289`, `426-428`, `510-512`).
- Embedding and LM head: `embed_tokens` is the MTP's own module, loaded from the checkpoint
  `model.language_model.embed_tokens.*` (or from `mtp.embed_tokens` if present)
  (`mtp.py:95-121`, `203`). `lm_head` is loaded from `mtp.shared_head.head.*` if present,
  otherwise from the main `lm_head.*` (`mtp.py:109-120`). It is tied to `embed_tokens` only
  if `tie_word_embeddings` (`mtp.py:461-468`). With the checkpoint tensors listed by the
  user (no `mtp.shared_head`, no `mtp.embed_tokens`), **the MTP uses the main model's
  embedding and lm_head weights**.
- PLE is "forced off" for the MTP (`mtp.py:7`). The mechanism is not local. The layer is
  called with `input_ids=None` (`mtp.py:386-394`), which would raise if a PLE module existed
  (`model.py:398-399`), so the served MTP layer has no PLE.

### 4.2 Step-0 inputs: which hidden state
The target model stores **S_final** into `_mtp_hidden_buffer`. S_final is the multi-stream
[T, 4H] state after the last layer's MoE combine, which is also the input that the final
mixer normalizes (`model.py:582-600`, `797-802`). Comment: "pre-final-mixer multi-stream
hidden state". The runner passes it to the drafter instead of `h`:
`get_drafter_hidden_states` → `get_mtp_target_hidden_states()` (`model.py:1075-1076`;
`src/v1/worker/gpu/spec_decode/utils.py:25-39`; `src/v1/worker/gpu/model_runner.py:1032`,
`2433`). It is the post-combine, pre-mixer state, not the state before the last pending
combine.

Token alignment (`src/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:483-499`,
`352-355`): the draft input at target position p is the pair
(S_final[p], token at p+1), at position p. The draft input ids are the target ids shifted
left by one, and the last slot of each request gets the newly sampled (or next-prefill)
token. The draft output at p predicts the token at p+2. The MTP runs over all target tokens
of the step (prefill or verify), so its own KV cache is filled, and samples only at each
request's last valid token (`speculator.py:374-387`).

### 4.3 MTP forward (one step), `mtp.py:332-416`
```
e      = embed_tokens[t]                                       # bf16 [H]
ê      = GemmaRMSNorm_H(e;  w_e)                               # bf16 [H]
Ĥ      = GemmaRMSNorm_4H(Hin; w_h)                             # ONE rms over all 8192 elems
E      = fc_embedding(ê)                                       # bf16 [H]
F[s]   = fc_hidden(Ĥ[s])   for s = 0..3                        # same weight on every stream
S0     = F  (as [4H]),  B_pending = E,  ι_pending = None
S, u_a, ι_a  = attn_hc.combine_and_mix(S0, E, None)            # unit-weight: S'[s] = bf16(F[s] + E)
... rest of Qwen4ExpDecoderLayer exactly as 1.5 (QSA attention, mlp_hc, MoE) ...
S_mtp, h_mtp, _ = mtp.hyper_connection_mixer.combine_and_mix(S, B, ι_m)   # mtp.py:400-404
logits_draft    = h_mtp · W_lm^T                                # mtp.py:498-501, no extra norm
return (h_mtp, S_mtp)
```
GemmaRMSNorm (`layers/layernorm.py:143-181`): `y = bf16( fp32(x) * rsqrt(mean(fp32(x)^2) + ε)
* (1 + fp32(w)) )`. ε = `config.rms_norm_eps` (`mtp.py:270-275`).

**Pre-FC hidden norm.** `pre_fc_norm_hidden` has size 4H = 8192 and is applied to the
flattened [T, 8192] tensor, so it is **a single RMS over all four streams**, not per
stream. This is stated explicitly in the unfused AMD reference
(`amd/mtp.py:319-323`: `self.pre_fc_norm_hidden(hidden_states.flatten(-2))`). The NVIDIA
path uses `fused_pre_fc_norms_split` (`mtp.py:348-357`) **[NOT LOCAL]**. Its name and its
arguments (the full [T, 8192] view and the [8192] weight) indicate the same semantics.
**AMBIGUITY (low)**: this cannot be verified locally. Implement the AMD semantics. Both norms
share the same ε (`pre_fc_norm_embedding.variance_epsilon`, `mtp.py:356`).

**Embedding residual.** The AMD reference adds `E` to every stream explicitly
(`amd/mtp.py:325-328`: `inputs_embeds.unsqueeze(-2) + hidden_states`) and then calls the
layer with no pending output. The NVIDIA path passes `E` as `prev_block_output` with
`prev_injection=None` (`mtp.py:368`, `386-394`), which gives the unit-weight combine fused
with attn_hc's norm (1.2(d), `hc.py:584-585`). The two are bit-identical:
`bf16(fp32(F)+fp32(E))` = the correctly rounded bf16 sum.

### 4.4 Chaining for k draft steps
`MTPSpeculator` → `TargetDependentARSpeculator`
(`src/v1/worker/gpu/spec_decode/mtp/speculator.py`,
`target_dependent_ar/speculator.py`):
- The forward returns `(h_mtp, S_mtp)`. `h_mtp` is used for sampling/logits and `S_mtp` is
  the next hidden input (`speculator.py:332-337`).
- Step 0 (the "prefill" over the target's tokens): sample draft token d1 from
  `logits(h_mtp[last])`. Store `S_mtp[last]` as the next hidden input
  (`speculator.py:374-389`).
- Step k >= 1 (decode, one token per request): input token = previous draft token, hidden =
  previous step's `S_mtp` for that request (`_update_draft_inputs_kernel`,
  `speculator.py:657-676`). Position and seq_len are both incremented by 1
  (`speculator.py:678-689`). The same single MTP layer is reused
  (`current_step_idx = spec_step_idx % num_mtp_layers`, `mtp.py:370`), and its KV cache is
  appended. The draft never feeds `h_mtp` back. The hidden input is always the
  pre-final-mixer multi-stream state ("scheme A", `mtp.py:11-13`, `361-364`).
- QSA top-k sharing: if the draft config has `index_share_for_mtp_iteration`, step 0
  computes the indexer top-k and steps 1+ reuse it (`skip_topk`,
  `src/.../mtp/speculator.py:31-63`; `mtp.py:304-314`).
- After verification, the next iteration's step 0 re-runs the MTP over the accepted target
  tokens, using target S_final. Rejected positions are excluded through `num_rejected`
  (`speculator.py:471-492`).

---------------------------------------------------------------------------------------------

## 5. Ambiguities and NOT-LOCAL items (summary)

1. Router logits dtype (bf16 vs fp32) depends on an external `set_out_dtype` call (2.1).
2. topk_softmax tie-break (lower index), renormalization formula and softmax precision come
   from the upstream CUDA kernel, which is not in the tree (2.1).
3. Inner roundings of the routed fused MoE kernel are not in the tree (2.2).
4. The shared-expert gate in the non-deferred path (`Qwen3MoeMLP`) is not in the tree (2.3).
5. The NVIDIA `fused_pre_fc_norms_split` is not in the tree; the semantics are taken from
   the AMD unfused path (4.3).
6. `norm_topk_prob`, `rms_norm_eps`, `hidden_act` (assumed `silu`), `tie_word_embeddings`,
   `ple_layer_ids`, `layer_types` and `generation_config` have to come from the checkpoint
   config; none is local.
7. Platform dependence of HC roundings: on SM100, the down+SiLU and up-gate kernels skip
   some bf16 roundings (1.2(b), (c)). On GB10/sm_121 (the DGX) the generic rounding
   described here applies.
8. How PLE is disabled for the MTP (via the draft config) is not local (4.1). PLE itself
   (main-model layers in `ple_layer_ids`) is out of scope, except that it forces a
   materializing combine before the layer (1.5).
