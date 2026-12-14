# Qwen4-35B-A3B: QSA full-attention layer (Qwen4ExpQSAAttention): implementation spec

Scope: the 10 full-attention layers (3, 7, ..., 39) and the MTP layer (same class,
`layer_type="qwen_sparse_attention"`, `nvidia/mtp.py:254-259`). BF16 model, BF16 main KV
cache, BF16 indexer cache (the defaults), text-only input, TP=1.

Path abbreviations (all under `ref/`):
- `NQ` = `models/qwen4_exp/nvidia/qsa.py`
- `NI` = `models/qwen4_exp/nvidia/qsa_indexer.py`
- `CI` = `models/qwen4_exp/common/qsa_indexer.py`
- `OQ` = `models/qwen4_exp/nvidia/ops/qsa.py`
- `OI` = `models/qwen4_exp/nvidia/ops/qsa_indexer.py`
- `OP` = `models/qwen4_exp/nvidia/ops/qsa_prepare.py` (the fused production path)
- `OF` = `models/qwen4_exp/nvidia/ops/qsa_flashinfer.py`
- `Q3N` = `model_executor/models/qwen3_next.py`
- `LN` = `model_executor/layers/layernorm.py`
- `MR` = `model_executor/layers/rotary_embedding/mrope.py`

Notation: T = tokens in the step, x ∈ bf16[T, 2048] is the attention input (the block input
after hyper-connection mixing, `nvidia/model.py:420-425`; this layer applies no input norm).
p = 0-based logical position of a token in its sequence. "→bf16" marks a rounding point
(round to nearest even). Everything else is fp32.

---

## 0. Constants

| symbol | value | source |
|---|---|---|
| Hq (query heads) | 16 | config |
| Hkv (KV heads) | 2 | config |
| D (head dim) | 256 | config, `NQ:796` |
| G (GQA group size) | Hq/Hkv = 8 | `OQ:153` (`first_head = kv_head * GROUP_SIZE`) |
| rotary_dim | 64 = 256 × 0.25 | `NI:83` (the fused path requires `rotary_dim == 64`), `MR:362-363` (`sum(mrope_section)=32 == rotary_dim//2`) |
| softmax scale | 256^-0.5 = 1/16 | `NQ:799`, `OQ:797` |
| Hi (indexer q heads) | 4 | config, `NI:115` |
| Di (indexer head dim) | 128 | `NI:117` |
| indexer kv heads | 1 | `NI:116` |
| R (compress ratio) | 4 | `NI:119` |
| budget (token_topk) | 2048 | `NI:118` |
| K_blk (block_topk) | 2048/4 = 512 | `NI:199-201` |
| selection width | 512·4 + 4 − 1 = 2051 tokens | `OI:284-286`, `NI:204-206` |
| eps | 1e-6 | config (`NQ:827-828`, `NI:154-161`) |

`attn_output_gate` is forced True for these layers regardless of config (`NQ:800-802`).

---

## 1. Fused QKV(+indexer) projection

`NQ:1124-1130`: one GEMM `qkv = x · Wᵀ` with W = concat of rows
`[q_proj (8192) ; k_proj (512) ; v_proj (512) ; indexer.index_qk_proj (640)]` (shard ids 0,1,2,3:
`NQ:96-159`, `NQ:963-971`, `NQ:937-944`). Output split `[2·q_size + 2·kv_size = 9216, 640]`
(`NQ:1126-1128`). Mathematically identical to four separate GEMMs on the same x.

**Rounding:** GEMM fp32 accumulate → bf16 output (`qkv`, `projected_qk`).

### 1.1 q_proj layout: per-head interleave of query and gate
`Q3N:457-465`: `q_gate.view(T, Hq, 2·D)` then `torch.chunk(.., 2, dim=-1)`. The fused kernel
confirms it (`OP:205` `src = row + 2*head*MAIN_D`; gate at `src + MAIN_D`, `OP:260`).

For head h ∈ [0,16), with the q_proj output vector u ∈ bf16[8192]:
- query_h = u[512·h : 512·h + 256]
- gate_h  = u[512·h + 256 : 512·h + 512]

So q_proj.weight rows are [q0 (256), g0 (256), q1, g1, ..., q15, g15]. It is **not**
all-queries-then-all-gates.

### 1.2 k_proj, v_proj
k ∈ bf16[2, 256] = rows 8192..8703 of the fused output, kv head j = [256·j, 256·j+256).
v ∈ bf16[2, 256] = rows 8704..9215 (`OP:202` `src = row + (2*MAIN_HQ + kv_head)*MAIN_D`,
`OP:241` `v = src + MAIN_HK*MAIN_D`).

### 1.3 index_qk_proj (640 outputs)
`NI:273-279`: split `(Hi·Di = 512, 1·Di = 128)`:
- qi_h = w[128·h : 128·h + 128], h = 0..3 (`NI:334`, reshape `[-1, 4, 128]`)
- ki_raw = w[512 : 640] (a single shared indexer key, MQA)

---

## 2. Main Q/K: RMSNorm (Gemma form) + partial RoPE

### 2.1 RMSNorm form: x·(1+w)
`NQ:827-828` use `GemmaRMSNorm`: `LN:145-151` ("x * (1 + w)"), `LN:171` `weight = self.weight.float() + 1.0`.
Fused: `OP:207` `w = load(weight).to(fp32) + 1.0`. Checkpoint q_norm/k_norm weights are the
zero-centred offsets. Per head (256 dims), fp32:

```
r = rsqrt(mean_d(x_d²) + 1e-6)          # x = bf16 query_h or k_j upcast to fp32
y_d = x_d · r · (1 + w_d)
```
(`OP:223-225`). q_norm is shared across all 16 heads and k_norm across both KV heads.
**Not** applied to V or to the gate.

### 2.2 Rounding inside norm+RoPE (reference = fused kernel `OP:223-231` / `_store_rotated` `OP:89-106`)
- dims 0..63 (rotated): y_d →bf16 (`OP:228-229`, matching unfused GemmaRMSNorm output dtype,
  `LN:150` "(x * w).to(orig_dtype)"), upcast, RoPE in fp32 with bf16-valued cos/sin
  (`OP:219-220`), result →bf16 (`OP:92`).
- dims 64..255 (pass-through): y_d computed in fp32 and →bf16 once at store (`OP:104`).
Net effect: every element of q and k is bf16; the rotated part is rounded twice (after the norm and after RoPE).

### 2.3 RoPE: which dims, which style
- Rotated dims: the **first 64** of each 256-dim head; 64..255 untouched
  (`MR:417-418` `query[..., :rotary_dim]`; `OP:104-106`).
- Style: **NeoX (half-split) inside the 64-dim slice**: pair (i, i+32), i = 0..31
  (`OP:195` `HALF = D//4 = 32` with indexer D=128; `OP:226-231`; fused path requires
  `is_neox_style`, `NQ:844`; `MR:96-127` NeoX branch).
```
o_i      = a_i·cos_i − a_{i+32}·sin_i
o_{i+32} = a_{i+32}·cos_i + a_i·sin_i        i = 0..31
```
- cos/sin table: row for position p is `[cos_0..cos_31, sin_0..sin_31]` (64 entries,
  `OP:219-220` `cos_sin_ptr + pos*(D//2) + rot` and `+ HALF`).
- inv_freq (standard vLLM `RotaryEmbeddingBase`, *not present in the local ref*, see A1):
  `inv_freq_i = 1e7^(−2i/64)`, i = 0..31; `cos_i(p) = cos(p · inv_freq_i)`,
  `sin_i(p) = sin(p · inv_freq_i)`, computed in fp32 then stored as bf16 (the cache dtype must be
  fp16/bf16 for the fused path, `NQ:838-841`; Q3N:399-402). No YaRN / scaling factor
  (`MR:365-373`: scaling only if `scaling_factor` is set; config has none).

### 2.4 MRoPE interleave for text-only input
Text positions are `arange(len)` replicated on 3 axes (`nvidia/model.py:1078-1084`:
`positions.unsqueeze(0).expand(3, -1)`). Interleaved MRoPE picks, for each frequency
pair index i ∈ [0,32), which axis' position to use: H if `i%3==1 and i<33`, W if
`i%3==2 and i<30`, else T (`MR:235-245`; Triton `MR:65-72`; fused `OP:214-218`,
`OP:27-32`). All three axes index the **same** cos/sin table at column i
(`OP:28-29` comment), so when t = h = w = p, every pair uses cos_i(p)/sin_i(p):
**MRoPE collapses exactly to plain 1-D NeoX partial RoPE at position p.** `mrope_section`
[11,11,10] therefore has no effect for text. (The `<=` vs `<` mask difference between `MR:68,71`/`OP:30-31` and `MR:241-242` only touches i=33/30, which are never H/W by the `%3` test, so it is moot.)

`mrope_positions_factor` only enlarges the cos/sin table length (`MR:346-350`) and does not change values.

---

## 3. Main sparse attention (GQA)

### 3.1 GQA mapping
Query head h uses KV head `h // 8` (`OQ:153`, `GROUP_SIZE = Hq/Hkv`). Heads 0-7 → kv0,
heads 8-15 → kv1.

### 3.2 Which tokens are attended (per query token, shared by all 16 heads and both KV heads)
Inputs: the selected block IDs `B[0..511]` (int32, valid entries first, then −1; §5) and the
query position p. Token set (`OI:247-281` `qsa_selected_tokens`, `OI:235-244`
`qsa_selection_count`):
```
n      = p + 1                       # causal length
V      = n // 4                      # complete groups visible
E      = min(V, 512) · 4             # expanded columns
tail   = tokens [4V, n)              # the open (incomplete) group, 0..3 tokens
S(p)   = { 4·B[c//4] + (c % 4) : c < E, B[c//4] ≥ 0 }  ∪  tail
```
- Selected blocks are expanded to all 4 of their tokens.
- The **open group's causal tail is always included** (tokens 4V..p).
- **No sink tokens, no sliding window, no forced local block.** (Neither the kernels nor the
  owner add any. Grep for sink/window finds nothing relevant.)
- **If p%4 == 3, the query's own group is complete.** It becomes an ordinary candidate block,
  and the tail is empty (n − 4V = 0). When V > 512 the token's own K/V is attended only if
  its block wins the top-k. See A4.
- Positions are the batch's logical positions (`NQ:1083-1085`). The exception is MTP
  index-sharing, see §7.

### 3.3 Score / softmax / PV (`OQ:141-292`, split-K merge `OQ:317-376`)
For q-head h, kv-head j = h//8, over tokens t ∈ S(p):
```
s_t   = (q_h · k_{j,t}) · (1/16)          # bf16 inputs, fp32 accumulate (tl.dot), OQ:241,245
m     = max_t s_t
P_t   = exp(s_t − m)                      # fp32 (exp2 with log2e folded, OQ:172, 248-250)
acc   = Σ_t bf16(P_t) · v_{j,t}           # P →bf16 before PV dot (OQ:252-253), fp32 accum
L     = Σ_t P_t                           # fp32, from un-rounded P (OQ:257)
o_h   = acc / L                           # fp32 (OQ:265-270); 0 if S(p) empty
```
**Rounding points:** P cast to bf16 (V dtype) for the PV product (`OQ:252-253`). The
normalizer uses fp32 P. Online-softmax tiling/split order is free: the split-K merge
(`OQ:342-360`) is an exact LSE merge up to fp32 rounding. Note that the split-K path stores
fp32 partial outputs and rounds only after the merge (`OQ:363`).

FlashInfer prefill path (`OF:159-252`) is a different kernel computing the same function
(its internal P rounding is not visible here, see A6).

### 3.4 Output gate
`OQ:272-292` (single split) / `OQ:361-374` (merge), and identically `OF:134-152`:
```
o_h   →bf16                                   # "Preserve the unfused path's BF16 attention-output rounding", OQ:273-275
out_h = bf16( fp32(o_h) · sigmoid(fp32(gate_h)) )   # elementwise over 256 dims, OQ:276-290
```
`gate_h` is the **raw** bf16 q_proj gate slice (§1.1), with no norm and no RoPE
(`OP:260-261` copies it straight). This is the same convention as Qwen3NextAttention
`attn_output * sigmoid(gate)` (`Q3N:487-489`), applied per head per dim *before* o_proj.

### 3.5 o_proj
`NQ:1152-1154`: flatten `out` to [T, 4096] head-major (`h·256 + d`), `y = out · o_projᵀ`
(weight [2048, 4096], no bias, `NQ:813-820`). fp32 accumulate →bf16. There is no residual
here; the residual/hyper-connection combine is outside this layer (`nvidia/model.py:432-435`).

---

## 4. Indexer: query and compressed keys

### 4.1 Indexer query (per token, 4 heads × 128)
`NI:334-337` (unfused reference), fused `OP:266-322` + `_norm_rope_preloaded` `OP:57-85`:
```
qi_h' = GemmaRMSNorm_128(qi_h; q_layernorm.weight)   # (1+w), fp32 → bf16 (OP:75-76: .to(cos.dtype))
qi_h''= NeoX RoPE on dims 0..63 at position p        # pairs (i, i+32), i<32; dims 64..127 pass
store → bf16 (indexer dtype)                          # NI:337, OP:315-321
```
The cos/sin table is the **same** table as the main attention: rotary_dim 64,
θ = 1e7, position p (`NI:30-61` reuses `rotary_emb`; `NI:135`; `OP:292-302`). q_layernorm is
shared by all 4 heads.

### 4.2 Compressed key of group g (tokens 4g .. 4g+3)
Produced when the group completes, i.e. when the token with p = 4g+3 is processed
(`CI:185-188`, `CI:306-328`: compressed slot valid only if `(p+1) % R == 0`). Fused:
`OP:343-477`; unfused: `OQ:416-562` + `NI:349-377`.
```
pooled = bf16( (ki_raw[4g] + ki_raw[4g+1] + ki_raw[4g+2] + ki_raw[4g+3]) / 4 )   # fp32 sum (OP:397-401, OQ:487-517); pooled tensor is bf16 (OQ:1260-1264)
kc     = GemmaRMSNorm_128(pooled; k_layernorm.weight)   → bf16  (NI:361-363, OP:465-467)
kc'    = NeoX RoPE on dims 0..63 at position 4g (the group's FIRST token) → bf16  (NI:364-372, OQ:522/555, OP:403/451)
store kc' in compressed cache row g (bf16)
```
- Pooling = **plain arithmetic mean of the 4 raw (un-normalized, un-roped) keys**. There are
  no weights, and the mean is taken over exactly the tokens 4g..4g+3 (`OQ:487-488`
  `position = end − (R−1−offset)`).
- Normalisation happens **after** pooling. RoPE uses the group's first position 4g, not the
  last.
- Members of the group that came from earlier steps are read from the raw-key ring (§6).
- In the fused kernel, `_norm_rope_preloaded` does the RoPE in Triton bf16 arithmetic (see A5).

### 4.3 Score (weight-free, ReLU-summed MQA)
For a query token at p and each visible compressed block g < V(p) (`OI:20-114` decode,
`OI:125-232` prefill):
```
score(p, g) = Σ_{h=0..3} max(0, qi_h''(p) · kc'_g)     # bf16 dot, fp32 accum (out_dtype fp32), ReLU per head, fp32 sum
```
- No 1/sqrt(d) scale, no per-head weights, no softmax (`OI:101-107`, `OI:220-222`).
  Logits are fp32. Columns ≥ V(p) are never written and never considered (`OI:111-113`, `OI:223-227`).
- V(p) = min((p+1)//4, seq_len//4) = (p+1)//4 for causal rows (`CI:278-284`, `CI:528-535`).
  Blocks completed earlier in the **same** chunk are visible, because the prepare kernel writes them
  before selection (`NI:298-331` precedes `NI:402-440`).

### 4.4 Top-k selection
`OI:572-610` (`_topk`), `OI:537-569` (gvr2): pick the K_blk = 512 compressed blocks with the
largest `score` among columns [0, V(p)). Output: int32[512] block IDs
(request-relative, compressed-block units), valid first, padded with −1 (`NI:236-238`, `OI:558`
"-1-fills tokens shorter than block_topk").

### 4.5 Context ≤ budget → attention is exactly dense causal
If V(p) ≤ 512, all V blocks are selected (rows shorter than k are −1-filled, so every visible
column is returned). Then S(p) = blocks 0..V−1 (tokens 0..4V−1) ∪ tail [4V, p] = **all tokens 0..p**.
Condition: (p+1)//4 ≤ 512 ⇔ **p ≤ 2050 (sequence length ≤ 2051)**. Up to that point the
layer is plain dense causal GQA attention with gated output, and the indexer only has to keep
its caches up to date. Selection order does not change the result (softmax is permutation-invariant;
only fp32 summation order changes). From p = 2051 onward exactly 512·4 + (p+1)%4 tokens are
attended (`OI:235-244`).

---

## 5. Per-token dataflow (one layer, one step)

1. `qkv, qi, ki_raw = GEMM(x)` → bf16 (§1).
2. Main: q = RoPE(norm(query_h)), k = RoPE(norm(k_j)), v raw, gate raw (§2). Write k, v at the
   token's slot of the main paged cache (`OP:232-255`; unfused `NQ:1091-1096`).
3. Indexer: qi'' (§4.1). Store ki_raw into the raw ring. For every group completed in this step,
   build kc' and write it to the compressed cache (§4.2).
4. Select 512 blocks per token from the scores of qi'' against all visible kc' (§4.3-4.4).
5. Sparse attention over S(p) with GQA, softmax scale 1/16, bf16 P, then the gate (§3).
6. o_proj (§3.5).

Order inside a step: cache writes happen before selection and attention, so a token attends to
itself (when it is in the tail or in a selected block) and to all earlier tokens of the same chunk.

---

## 6. Cache contents required per layer (per sequence)

| cache | content | dtype / size | source |
|---|---|---|---|
| main K | post-norm, post-RoPE k, every token, 2 KV heads × 256 | bf16, 1024 B/token | `NQ:976-991`, `OP:254`, `NQ:472-476` (row = [K(256) \| V(256)] per kv head) |
| main V | raw v (no norm), every token, 2 × 256 | bf16, 1024 B/token | `OP:255` |
| compressed indexer K | kc'_g (normed, RoPE at 4g), one row per **complete** group | bf16[128] = 256 B per 4 tokens | `CI:919-932`, `CI:165-193` |
| raw indexer-K ring | ki_raw (un-normed, un-roped) of the most recent tokens, ring slot = p mod C, C = round_up(4 + num_spec_tokens, 4) | bf16[128] per slot (+3×int64 MRoPE positions when `uses_mrope`) | `CI:866-916`, `CI:112-162`, `OP:479-533` |

Notes:
- Engine minimum for the raw ring: the ≤3 raw keys of the currently open group, plus any
  speculative rows not yet accepted. The ring exists so that a group straddling two steps can be
  pooled (`OQ:485-486`, `OP:385-392`). With text-only input the stored MRoPE positions equal p,
  so they can be dropped and 4g used directly (`OQ:554-555` non-MRoPE path).
- The ring writer commits only the last min(query_len, C) tokens of each request
  (`OP:483-505`, `CI:150-155`).
- The main KV cache holds **every** token, because sparsity is in reads, not storage. The full K/V
  must be kept for the whole context.
- The MTP layer has its own main/indexer caches and weights (separate layer prefix).

---

## 7. MTP specifics (index sharing)
- MTP step 0 runs its own indexer and selection like any layer.
- If the draft config sets `index_share_for_mtp_iteration`, later draft steps set
  `skip_topk = True`. They still update the indexer caches (`NI:143-145`, `NI:390-393`), but they
  reuse step 0's block IDs **and step 0's query position** for the tail (`NQ:949-952`,
  `NQ:1082-1090`, `nvidia/mtp.py:221-227, 304-314`). Taken literally, the tail of a later draft
  step stops at the step-0 position (A7).
- The top-k buffer is shared storage between target and draft (`nvidia/mtp.py:209-211`); the
  values are recomputed per layer per step.

---

## 8. Rounding-point checklist (BF16 cache, BF16 indexer)

1. Fused GEMM output (q, gate, k, v, qi, ki_raw) → bf16.
2. Main q/k RMSNorm output (rotated dims 0..63) → bf16 (`OP:228-229`).
3. Main q/k after RoPE (dims 0..63) → bf16, pass-through dims (64..255) → bf16 once (`OP:89-106`).
4. cos/sin table values are bf16 (A1).
5. P → bf16 before the PV dot (`OQ:252-253`).
6. Attention output o_h → bf16 before the gate (`OQ:275`, `OQ:363`).
7. Gated output → bf16 (bf16 output tensor, `OQ:285-290`).
8. o_proj output → bf16.
9. Indexer q RMSNorm output → bf16 (`OP:76`), RoPE → bf16 (A5), stored bf16.
10. Pooled raw key → bf16 (`OP:399-401`, `OQ:1260`).
11. Compressed key RMSNorm → bf16, RoPE → bf16, stored bf16.
12. Indexer logits fp32 (no rounding); top-k on fp32.

---

## 9. Ambiguities and unverified points

- **A1. inv_freq / cos-sin cache.** `RotaryEmbeddingBase` and `get_rope` are not in the local ref
  (only `mrope.py` is). The formula `1/θ^(2i/rotary_dim)` and the fp32 `t·inv_freq` → cos/sin →
  cast-to-bf16 procedure are standard vLLM behaviour, not checked here. The same goes for
  `rotary_dim = int(256 × partial_rotary_factor)`, although rotary_dim = 64 is independently
  confirmed (`NI:83`, `MR:363`). For bit-exactness at large p, compute freqs in fp32 exactly as
  `float(p) * inv_freq_fp32` and apply fp32 cos/sin before rounding to bf16.
- **A2. Top-k semantics.** `persistent_topk` / `cooperative_topk` (CUDA `_C` ops) and FlashInfer
  gvr2 are not in the ref. The following are assumed: "largest values", every column returned
  when V ≤ k (the gvr2 comment `OI:558` supports this), and implementation-defined tie-breaking
  and output order. Ties change which blocks are selected; order does not change the math.
- **A3. Dense threshold.** "Exactly dense for p ≤ 2050" relies on A2 (all columns returned when V ≤ 512).
- **A4. The query's own complete group is not forced.** For V > 512 and p%4 == 3, token p's own
  K/V is attended only if block p//4 is in the top-512. This is what the code does
  (`OI:263-281`). It is not documented as intentional.
- **A5. Indexer RoPE arithmetic precision.** In `_norm_rope_preloaded` (`OP:76-83`) the normed
  vector is cast to the cos/sin dtype (bf16), and `r0*cos − r1*sin` runs on bf16 tensors in
  Triton, so intermediate rounding is compiler-defined. The unfused path calls the
  `apply_rotary_emb` custom op (`NI:56-60`, source not local). Recommendation: compute in fp32
  from bf16 inputs and round once (difference ≤ ~1 bf16 ulp; it only affects block ranking).
- **A6. FlashInfer prefill kernel internals** (P precision, accumulation order) are opaque. It is
  the same function, with the gate applied after a bf16 output (`OF:134-152`, `OF:246-252`).
- **A7. MTP index-sharing tail.** With skip_topk, attention uses step 0's position for the tail,
  so newer draft tokens in the open group may be excluded. This follows from `NQ:1082-1090` +
  `OI:263-267`. Confirm before reproducing; it only matters for draft quality, not target
  correctness.
- **A8. Exclusions.** FP8/NVFP4 KV caches, the fp8 indexer cache, HiSparse (host-offloaded KV;
  same math through `valid_counts`, `NQ:644-658`) and TP > 1 sharding are out of scope.
