# Qwen4-35B-A3B: Gated DeltaNet linear-attention layer, implementation spec

Scope: the `linear_attention` decoder layers (30 of 40) built by
`QwenGatedDeltaNetAttention(config, gqa_interleaved_layout=False, overlap_ba_proj=True, reduce_results=...)`.

All paths are relative to `scratchpad/dgx/ref/`. Abbreviations:
- `QG` = `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
- `BASE` = `model_executor/layers/mamba/gdn/base.py`
- `LN` = `model_executor/layers/layernorm.py`
- `M` = `models/qwen4_exp/nvidia/model.py`
- `Q35` = `model_executor/models/qwen3_5.py`
- `FSG` = `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py`
- `FR` = `third_party/flash_linear_attention/ops/fused_recurrent.py`
- `FPP` = `third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py`
- `MTP` = `third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py`
- `L2` = `third_party/flash_linear_attention/ops/l2norm.py`
- `LG` = `third_party/flash_linear_attention/ops/layernorm_guard.py`
- `OP` = `third_party/flash_linear_attention/ops/op.py`
- `CH` = `third_party/flash_linear_attention/ops/chunk.py` (with `chunk_o.py`, `chunk_delta_h.py`, `wy_fast.py`, `chunk_scaled_dot_kkt.py`)
- `CC` = `model_executor/layers/mamba/ops/causal_conv1d.py`
- `GPC` = `model_executor/layers/mamba/ops/gdn_prefill_conv.py`
- `QSA` = `models/qwen4_exp/nvidia/qsa.py`

Config facts used (from config.json, supplied by the coordinator): there is **no** `linear_allow_neg_eigval` key,
`output_gate_type = "sigmoid"`, and `mamba_ssm_dtype = "float32"`.

## 0. Source availability

Read for this spec: the Python layer, the FLA ops listed above, and the conv ops.
**Still missing:** `mamba_utils.py` (`MambaStateShapeCalculator` / `MambaStateDtypeCalculator`), the HF config
class, the vLLM config code that maps `mamba_ssm_dtype` to the cache dtype, and the CUDA sources of
`csrc/mamba/gdn_prefill_conv.cu` and `ops.fused_gdn_decode_post_conv_mtp` (only their Python wrappers and the
Triton port are present).

Tags: **[SRC]** = read in source, with file:line. **[NV]** = not verifiable from what is in `ref/`.

## 1. Interface and dimensions [SRC]

| symbol | value | source |
|---|---|---|
| D (hidden) | 2048 | config |
| H_k (key heads) | 16 | `QG:760` |
| H_v (value heads) | 32 | `QG:761` |
| d_k | 128 | `QG:762` |
| d_v | 128 | `QG:763` |
| W (conv kernel) | 4 | `QG:764` |
| key_dim = H_k·d_k | 2048 | `QG:765` |
| value_dim = H_v·d_v | 4096 | `QG:766` |
| conv_dim = 2·key_dim + value_dim | 8192 | `QG:788` |
| eps (gated norm) | rms_norm_eps = 1e-6 | `BASE:38`, `QG:856` (no `norm_eps` passed from `M:314-321`) |
| conv activation | `config.hidden_act` = silu | `BASE:37`, `QG:2065/2119/2135/2682` |

- Input: `block_input` [T, 2048] bf16, the hyper-connection-mixed hidden state (`M:418-419`).
- Output: `attn_out` [T, 2048] bf16. With TP the result is all-reduced, unless HC sequence parallel is on
  (`M:319`, `QG:863-871`).
- Path on NVIDIA: `forward` → `forward_cuda` (`QG:784-785, 1384-1388, 1453-1576`).

## 2. Input projections and weight layout [SRC]

### 2.1 Fused modules and checkpoint mapping
- `in_proj_qkvz` = MergedColumnParallelLinear(2048 → [2048, 2048, 4096, 4096]) = [q, k, v, z], no bias.
  With `gqa_interleaved_layout=False` the sub-blocks are independent (`QG:1109-1133`, comment at `QG:1117-1121`).
- `in_proj_ba` = MergedColumnParallelLinear(2048 → [32, 32]) = [b, a], no bias (`QG:1135-1157`).
- Checkpoint mapping (`Q35:224-232`, inherited via `M:502`):
  - `in_proj_qkv.weight` [8192, 2048] → (q, k, v)
  - `in_proj_z.weight` [4096, 2048] → z
  - `in_proj_b.weight` [32, 2048] → b
  - `in_proj_a.weight` [32, 2048] → a

The `in_proj_qkv` rows are already **q (0..2047), k (2048..4095), v (4096..8191)** (`QG:1249-1258, 1520-1527`).

### 2.2 Per-token math (bf16 GEMMs with fp32 accumulation, bf16 outputs)
```
qkv = x @ W_qkv^T   # [T, 8192] bf16
z   = x @ W_z^T     # [T, 4096] bf16 -> view [T, 32, 128]    (QG:1524-1526)
b   = x @ W_b^T     # [T, 32]   bf16  (first half of ba)     (QG:1527, 1177-1185)
a   = x @ W_a^T     # [T, 32]   bf16  (second half)
```
Within `qkv`: q = cols 0:2048 as [16 × 128], k = 2048:4096 as [16 × 128], v = 4096:8192 as [32 × 128].
Each block is head-major (`QG:1360-1380`; the packed decode kernel addresses `q_off = i_h*K`,
`k_off = H*K + i_h*K`, `v_off = 2*H*K + i_hv*V`, `FR:311-313`).
z is head-major per value head. `b[:, j]` and `a[:, j]` belong to value head j.
`overlap_ba_proj` is only a stream optimisation (`QG:817-828, 1471-1488`).

## 3. Causal depthwise conv1d (q, k, v channels only) [SRC]

### 3.1 Weights
`conv1d.weight` [8192, 1, 4] is used as [8192, 4] (`QG:1086-1093, 2037-2039`). There is **no bias** (`QG:1090`).
Channel order is q | k | v (`QG:1094-1105`).

### 3.2 Tap order and formula
Decode kernel (`CC:884-893, 949-959, 1010-1020, 1073`): `col0, col1, col2` are the three cached previous
inputs, oldest first. They pair with `w[:,0], w[:,1], w[:,2]`; the **current token pairs with `w[:,3]`**:
```
acc   = 0 (fp32)                                   (CC:943; no bias)
acc  += x_{t-3}*w0 + x_{t-2}*w1 + x_{t-1}*w2 + x_t*w3   (CC:1073)
y_t   = acc / (1 + exp(-acc))                      (silu, fp32, CC:1103-1104)
```
Then y_t is stored to the output tensor (`CC:1112`) and cast back to the input dtype (bf16) (`CC:1178-1179, 1301`).

Precision detail [SRC, Triton semantics]: `matrix_x * matrix_w` multiplies two bf16 values (the state, x and
w are not up-cast; `CC:887-893, 951-959, 1001-1020`). In Triton the product of two bf16 tensors has dtype bf16,
so each product is rounded to bf16 and then added to the fp32 accumulator. For bit-closeness, do
`acc += float(bf16(x*w))`. For plain closeness, fp32 products are fine.

### 3.3 State
- [SRC] Contents: the **last 3 raw, pre-activation inputs**. After the token, the state becomes
  `[x_{t-2}, x_{t-1}, x_t]` (`CC:904-985`: `new_conv_state = where(mask, old_state[seqlen:], x)`, stored at
  `CC:985`, then the window is rotated at `CC:1080-1083`).
- [SRC] Prefill without an initial state: the previous taps are **zeros** (`CC:174-187`).
- [SRC] Layout seen by the kernels: (cache_line, dim=8192, state_len=3) (`CC:1141, 1207`; `QG:2021-2027`).
- Dtype: `causal_conv1d_update` casts x to `conv_state.dtype` (`CC:1179`). The fused prefill kernel requires
  `conv_states.dtype == x.dtype == bf16` (`GPC:34-36`), and the AITER/CUDA fused-decode checks require a
  bf16 conv cache (`QG:997, 1071`). So the conv state is **bf16** in the reference configuration.
  [NV] The calculator that picks it (`mamba_cache_dtype` "auto" → model dtype) is in the missing `mamba_utils.py`.

## 4. Post-conv preparation: q/k L2 norm, scale, beta, g [SRC]

### 4.1 Split
`q = y[:, :2048] → [16,128]`, `k = y[:, 2048:4096] → [16,128]`, `v = y[:, 4096:] → [32,128]` (`QG:1348-1382`).
v is used as it is.

### 4.2 L2 normalisation (per key head, over 128 dims, fp32, eps = 1e-6 **inside** the sqrt)
- Packed decode: `q = q / sqrt(Σq² + 1e-6)` (and the same for k) (`FR:318-320`).
- `fused_sigmoid_gating` decode: `q = q * rsqrt(Σq² + 1e-6)` (`FSG:141-143`).
- Prefill prep: `q * 1/sqrt(Σq² + 1e-6)`, `L2NORM_EPS=1e-6` (`FPP:97-104, 255`).
- Standalone `l2norm_fwd`: `x / sqrt(Σx² + eps)`, eps default 1e-6 (`L2:52, 88, 105, 140`).

All forms are `x / sqrt(Σx² + 1e-6)`. The eps is never added after the sqrt.

### 4.3 Query scale
`scale = 128^-0.5` (`QG:2698` for packed decode; `FSG:224-225` default `K^-0.5`; `CH:262-263`).
- In decode, q is multiplied **after** L2 normalisation: `b_q = b_q * scale` (`FR:321`, `FSG:144`). k is not scaled.
- The chunked prefill applies the scale to the output (`b_o*scale + (A·v)*scale`, `chunk_o.py:133`).
  This is mathematically identical.

### 4.4 beta
- `beta_scale = 2.0 if getattr(config, "linear_allow_neg_eigval", False) else 1.0` (`QG:752-754`). The key is
  absent from config.json, so **beta_scale = 1.0**.
- `β = sigmoid(float32(b))` (`FR:324, 330`; `FSG:127, 137-139`; `FPP:147, 158-160`). Range (0, 1), fp32.
  The packed decode kernel has no beta_scale and is only enabled when it equals 1 (`QG:912-914`).

### 4.5 Decay g
```
x  = float32(a) + float32(dt_bias)
sp = (x <= 20) ? log(1 + exp(x)) : x                 # softplus, beta=1, threshold=20
g  = -exp(float32(A_log)) * sp                        # fp32, g <= 0
α  = exp(g)
```
Sources: packed decode `FR:323-332` (`SOFTPLUS_THRESHOLD=20.0`, `FR:518`); fused_sigmoid `FSG:130-134`
(beta=1.0, threshold=20.0 defaults, `FSG:192-193`); MTP `MTP:73, 82-83`.
- The prefill prep uses the numerically stable form `x>0 ? x + log(1+exp(-x)) : log(1+exp(x))`, then the same
  threshold (`FPP:151-152`). It is equal in exact arithmetic.
- `exp` and `log` are `tl.exp` / `tl.log` unless `FLA_USE_FAST_OPS=1` (`OP:16-25`).
- A_log is an fp32 parameter (`QG:748, 837-842`; `GPC:77` asserts fp32). dt_bias is created with the default
  (model) dtype, i.e. bf16 (`QG:834-836`; `GPC:78` accepts bf16 or fp32). It is up-cast before use.
- g is fp32 (`FPP:32, 219`; `QG:453`). Prefill keeps it in log space; FlashInfer receives exp(g)
  (`QG:529-531`, `FPP:155-156`).

## 5. Head mapping (16 key heads → 32 value heads) [SRC]
**Value head j uses key head j // 2** (block grouping: value heads 2h and 2h+1 share q/k head h).
- Packed decode on the flat [q|k|v] buffer: `i_h = i_hv // (HV // H)` (`FR:289`), with q/k addressed by `i_h` and
  v by `i_hv` (`FR:311-313`).
- `fused_sigmoid_gating`: `i_h = i_hv // (HV // H)` (`FSG:65`).
- Chunked prefill: `i_h // (H // Hg)` for q/k with H = value heads and Hg = key heads (`chunk_o.py:88-89`,
  `chunk_delta_h.py:107`, `wy_fast.py:89`, `chunk_scaled_dot_kkt.py:77`).

The flat layout feeds the kernels directly (`QG:1520-1527` → `QG:2692-2703`), so this mapping applies to it.
z, b, a, A_log, dt_bias, the norm groups and the state are all indexed by value head j.

## 6. Recurrent state [SRC except where noted]
- Shape per sequence: **[H_v, d_v, d_k] = [32, 128, 128]**, element `S_j[v, k]`. The kernels address
  `i_hv*V*K + o_v*K + o_k` (`FR:307, 340`; `FSG:120, 168`). The validator reads `HV, V, K = initial_state.shape[-3:]`
  (`FR:407`); see also `QG:1035-1039, 1742-1749`.
- Dtype: `get_state_dtype()[1]` = `mamba_ssm_cache_dtype` (`QG:728-734`). The kernels load it as fp32 and store
  it back in the state dtype (`FR:308, 341`). **fp32** is the choice for this model: config.json has
  `mamba_ssm_dtype = "float32"`, and an fp32 state is a supported fast path (`FR:470-480`).
  [NV] The vLLM code that maps HF `mamba_ssm_dtype` to the cache dtype is not in `ref/`. Use fp32 either way.
- New sequence: zero state (`QG:2325-2327`; `FSG:103` starts from zeros).
- Size: 2 MiB per layer per sequence (fp32), so 60 MiB per sequence over 30 layers. Conv state: 8192·3·2 B =
  48 KiB per layer per sequence.

## 7. Per-token recurrence (decode, and exact token-by-token prefill) [SRC]
Reference kernel: `fused_recurrent_gated_delta_rule_packed_decode_kernel` (`FR:256-341`). The
`fused_sigmoid_gating_delta_rule_update` kernel (`FSG:123-157`) does the same thing. All fp32.

For value head j, key head h = j // 2:
```
q  = float(q_h);  k = float(k_h);  v = float(v_j)          # bf16 conv outputs     FR:314-316
q  = q / sqrt(Σq² + 1e-6);  k = k / sqrt(Σk² + 1e-6)       # FR:318-320
q  = q * 128^-0.5                                          # FR:321
g  = -exp(A_log_j) * softplus_thr20(float(a_j) + float(dt_bias_j))   # FR:323-329
β  = sigmoid(float(b_j))                                   # FR:330

S  = S * exp(g)                     # decay first                       FR:332
v' = v − S·k                        # v'[v] = v[v] − Σ_k S[v,k] k[k]   FR:333
v' = β · v'                         #                                   FR:334
S  = S + v' ⊗ k                     # S[v,k] += v'[v]·k[k]              FR:335
o  = S·q                            # o[v] = Σ_k S[v,k] q[k]            FR:336  (post-update state)
store o -> bf16;  store S -> state dtype (fp32)             # FR:337, 341
```
- The output is read from the **updated** state (`FR:335` before `FR:336`; `FSG:154-156`).
- Closed form ([v,k] orientation): `S_t = α_t S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, `o_t = S_t q_t`.
- The decode output buffer `core_attn_out` has dtype `hidden_states.dtype` = bf16 (`QG:1535-1539, 2686`), so o is
  rounded to bf16 at `FR:337`.
- Decode kernel choice on CUDA: the packed kernel when `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` is on
  (`QG:912-914, 1998-2010`), otherwise conv update + `fused_sigmoid_gating_delta_rule_update` (`QG:2126-2138, 2361-2381`).
  The math is identical.
- MTP / spec decode uses the same steps (`MTP:73-86`), applied to up to 9 tokens. Not covered further here.

## 8. Prefill (chunked) [SRC]
Pipeline (`QG:2076-2185, 2279-2346`):
1. Conv over the sequence: either the fused CUDA `gdn_prefill_conv` (bf16, no bias, silu; the conv and the prep
   happen in one kernel, `GPC:18-49, 52-109`; its CUDA source is absent, [NV] same math), or `causal_conv1d_fn`
   followed by `fused_post_conv_prep`.
2. `fused_post_conv_prep` (`FPP:167-266`): q and k are L2-normalised in fp32 and **stored in bf16**
   (`FPP:107-120, 216-217`). v is copied as it is. g and β are written in fp32 (`FPP:219-220`).
3. `chunk_gated_delta_rule` with `use_qk_l2norm_in_kernel=False` (`QG:2331-2344`), chunk size 64 (`CH:39-41`):
   - `g` is cumsum'ed within each chunk (`CH:39-41`).
   - `A = chunk_scaled_dot_kkt(k, β, g)` in fp32 (`CH:43-50`).
   - `A = solve_tril(A)`, **output in bf16** (`CH:51-53`).
   - `w, u = recompute_w_u(k, v, β, A, g)` (`CH:54-62`).
   - Chunk-state pass `chunk_gated_delta_rule_fwd_h` (`CH:63-75`).
   - Output `o = (q·hᵀ)·exp(g)·scale + (causal(q kᵀ ⊙ exp(g_i − g_j)))·v_new·scale`, stored in bf16
     (`chunk_o.py:113-134`).
   - The final state is scattered back to the cache (`QG:2346`).
   This equals section 7 token by token, up to rounding. Running prefill token by token with section 7 is exact.

## 9. Gated RMSNorm with z, then out_proj [SRC]
- Module: `RMSNormGated(128, eps=1e-6, group_size=None, norm_before_gate=True, activation=output_gate_type)`
  (`QG:847-861`), where `output_gate_type = getattr(config, "output_gate_type", "silu")`.
  **config.json has `output_gate_type = "sigmoid"`**, and the GDN layer reads that key, so **the gate is sigmoid(z),
  not silu(z)**. The full-attention layers do not read the key: they hard-code a sigmoid output gate
  (`QSA:800-802`).
- Per token, per value head j (group = 128 elements; `QG:1400` applies it to [T,32,128]):
  ```
  xf = float(o_j); zf = float(z_j); wf = float(norm.weight)
  y  = xf * rsqrt( mean(xf^2) + 1e-6 ) * wf          # LN:381-384; LG:139-164
  y  = y * sigmoid(zf)                               # norm_before_gate=True: gate after the norm. LN:393-394; LG:166-174
  out = bf16(y)                                      # LN:396; LG:177 stores into a tensor shaped like x (bf16)
  ```
- The weight is used **as-is (w), not 1 + w** (`LN:338-346, 384`; `LG:155, 164`). A single [128] weight is shared
  by all 32 heads (`QG:2907` expands it per head in the fused variant).
- CUDA runs `torch.ops.vllm.fla_rms_norm_gated` → `LG.rmsnorm_fn` (`LN:413-424, 432-454`). The kernel matches
  the native reference above.
- out_proj: RowParallelLinear(4096 → 2048, no bias) on `out.flatten(-2)` [T, 4096], head-major (`QG:863-871, 1401`).
  Output bf16.

## 10. Precision map (decode path first)

| step | dtype / rounding | source |
|---|---|---|
| x (block_input) | bf16 | model dtype |
| in_proj GEMMs (qkv, z, b, a) | bf16 out (fp32 accumulate) | |
| conv weights, conv state | bf16 | `QG:997,1071`, `GPC:34-36` |
| conv: products | bf16×bf16 → bf16 (Triton), summed into fp32 | `CC:1073`, acc fp32 `CC:943` |
| conv: silu | fp32 | `CC:1103-1104` |
| conv output | **rounded to bf16** | `CC:1112, 1301` |
| q/k L2 norm, scale, g, β | fp32 in registers (decode). Prefill: q/k **stored as bf16** after normalisation; g, β stored fp32 | `FR:314-330`; `FPP:107-120, 216-220` |
| A_log / dt_bias | fp32 / bf16 params, up-cast to fp32 | `QG:748, 834-842`; `FR:325-326` |
| state S | fp32 load, fp32 math, stored in state dtype (fp32) | `FR:308, 332-341` |
| attention output o | **rounded to bf16** | `FR:337`, `QG:1535-1539` |
| gated RMSNorm | fp32 math from bf16 o, z, w; output **rounded to bf16** | `LG:120-177`, `LN:370-396` |
| out_proj | bf16 out | |

**Decode-path rounding points to reproduce:**
1. projections → bf16
2. each conv tap product → bf16 (Triton semantics)
3. conv output → bf16
4. o → bf16
5. normed output → bf16
6. out_proj → bf16

Everything between the conv output and o (L2 norm, scale, gating, recurrence) stays in fp32. The state is fp32.

Prefill adds roundings that decode does not have: bf16 normalised q/k (`FPP`), bf16 `solve_tril` output (`CH:51-53`)
and bf16 tensor-core matmuls inside the chunk kernels.

## 11. Tensor parallel [SRC]
q, k, v and z are each sharded by heads (`QG:1122-1133`), as are the conv weights (`QG:1094-1105`), b/a, A_log
and dt_bias (`QG:835-845`). With TP=2, rank r holds key heads [8r, 8r+8) and value heads [16r, 16r+16), which
keeps the j//2 mapping local. out_proj is row-parallel with all-reduce.

## 12. Remaining open items
1. [NV] How `mamba_ssm_dtype: "float32"` maps to `mamba_ssm_cache_dtype`, and the conv cache default (bf16).
   `mamba_utils.py` and the vLLM config code are not in `ref/`. The fp32 state and bf16 conv state used here
   match every fast-path assertion in the source.
2. [NV] CUDA sources of `gdn_prefill_conv` and `fused_gdn_decode_post_conv_mtp` are absent. Their Python
   contracts and the Triton MTP port (`MTP:73-86, 126-131`) show the same formulas.
3. [NV] `output_gate_type` reaches the layer through the HF config object (`getattr`, `QG:847`). The
   Qwen4ExpTextConfig class is not in `ref/`. Standard HF configs keep unknown keys as attributes, so the
   gate is sigmoid.

Suggested validation: dump one GDN layer from vLLM (conv in/out, b, a, `core_attn_out`, the normed output,
the states) for one prompt plus 2 decode steps, and compare it token by token.
