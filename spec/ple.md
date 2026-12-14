# PLE layer (per-layer n-gram embedding): Qwen4-35B-A3B (qwen4_moe_text)

Derived only from the vLLM reference tree (read-only). Abbreviations for paths:

- `PL` = `ref/models/qwen4_exp/nvidia/ple_layer.py`
- `OPS` = `ref/models/qwen4_exp/common/ops/ple.py` (Triton kernels)
- `NGE` = `ref/models/qwen4_exp/nvidia/ngram_embedding.py`
- `CNGE` = `ref/models/qwen4_exp/common/ngram_embedding.py`
- `CPLE` = `ref/models/qwen4_exp/common/ple.py`
- `MODEL` = `ref/models/qwen4_exp/nvidia/model.py`
- `MS` = `ref/models/qwen4_exp/nvidia/model_state.py`

The older copies under `src/qwen4_exp/` are byte-identical to `ref` for all of the files above (checked with `diff`). The AMD variant (`ref/models/qwen4_exp/amd/ple_layer.py`) uses the same kernels (`amd/ple_layer.py:53`).

Constants used below: `H = hidden_size = 2048`, `HC = hc_count = 4`, `C = HC*H = 8192`, `E = ple_embed_dim = 2048`, `K = ple_conv_kernel_size = 4`, `D = dilation = ngram_size = 3`, `S = conv_state_len = (K-1)*D = 9`, `NG = ngram_size = 3`, `CTX = NG-1 = 2`, `HPN = heads_per_ngram = 8`, `NH = (NG-1)*HPN = 16` n-gram heads, `HD = E/NH = 128` (head dim), `EOS = 248044`, `eps = 1e-6`.

---

## 0. Where the layer runs and what it returns

- A decoder layer owns a PLE module iff `(layer_idx + 1) in config.ple_layer_ids` (`MODEL:297-298`). With `ple_layer_ids=[2]` this is **layer_idx 1**.
- `ple_dense_layer_id` = index of `layer_idx+1` in `sorted(set(ple_layer_ids))` (`MODEL:299-303`), so it is **0** here. It only feeds the hash multipliers and the vocabulary layout (section 2). Both are also stored in the checkpoint.
- In `DecoderLayer.forward`, PLE runs **first, before the attention hyper-connection mix** (`MODEL:389-405`):
  1. If the previous layer left a pending HC combine (`prev_block_output is not None`), it is materialized first: `hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)` (`MODEL:390-396`). So PLE always sees the fully materialized 4-stream residual state `X` of shape `[T, C=8192]` (bf16).
  2. `hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)` (`MODEL:400-405`). **The PLE output replaces the residual state.** It already contains the residual `X` (section 6). It is not added again by the caller.
  3. Then the normal `attn_hc.mix(hidden_states)` and the rest of the layer follow (`MODEL:408-412`).
- Stream layout of `X`: the token embedding is concatenated `hc_count` times along the last dim (`MODEL:681`, `torch.cat([hidden_states] * hc_count, dim=-1)`). So stream `s` (0..3) occupies columns `[s*H, (s+1)*H)`. Every per-stream quantity below uses this layout.

Overall dataflow for one token `t` (the details follow):

```
ids[t, 0..15]   = ngram_hash(tokens)                         (int64)
emb[t, 0..2047] = concat_h table[ids[t,h], 0..127]           (bf16, no scaling)
key[t, 0..8191] = emb @ Wk^T                                 (bf16)
val[t, 0..2047] = emb @ Wv^T                                 (bf16)
for each stream s:
   g[t,s]       = gate(RMSNorm_s(key), RMSNorm_s(X))         (scalar)
   gated[t,s,:] = g[t,s] * val                               (bf16)
   cin[t,s,:]   = RMSNorm_s(gated[t,s,:])                    (bf16) -> conv input
conv[t,c]       = silu( sum_k w[c,k] * cin[t - 9 + 3k, c] )  (dilated causal depthwise conv)
out[t,c]        = X[t,c] + (gated[t,c] + conv[t,c])          (bf16)
```

---

## 1. Inputs: `input_ids`, `query_start_loc`, `ngram_context`

- `input_ids`: the raw token ids of the tokens being processed in this step, flattened `[T]` (`PL:439`). This is the same tensor fed to the token embedding. The model needs raw ids even when embeddings are supplied (`MODEL:880`, `requires_raw_input_tokens = True`). `positions` play **no role** in PLE.
- `query_start_loc`: `[num_reqs+1]` int32 cumulative token offsets of the requests in the flattened batch (`MS:108-112`). Padding requests appear as trailing zero-length requests (`MS:111-112`).
- `ngram_context`: `[max_num_reqs, CTX=2]` **int32** (`MS:47-52`), built per step by `_prepare_ngram_context` (`MS:71-97`):
  - `context_end = num_computed_tokens[req]`, the absolute position (in the request's full token list = prompt + generated) of the **first** token in this step's chunk (`MS:83`).
  - Column `j` (j = 0, 1) holds `all_token_ids[req][context_end - 2 + j]` (`MS:53-58`, `MS:84`, `MS:87-89`). So **column 1 = the token right before the chunk** and column 0 = the token two before.
  - If that absolute index is `< 0` (start of sequence), the entry is `EOS` (`MS:85`, `MS:90-96`). The whole buffer is pre-filled with EOS (`MS:78`).
  - Note: the context is re-read every step from the committed token list. **The n-gram ids are therefore stateless.** Nothing needs rolling back for them after speculative rejection.
- For a single-sequence engine: keep the request's committed token list `tok[0..n-1]`. When processing tokens at absolute positions `p0 .. p0+L-1` (prefill chunk, a decode token with L=1, or a spec-verify chunk), the logical token sequence for hashing is `tok[p]` for `p < p0` (from history; EOS for `p < 0`) followed by the chunk's input ids.

---

## 2. N-gram id computation (16 ids per token)

Kernel: `_ple_ngram_ids_kernel` (`OPS:23-112`). CPU fallback with the same semantics: `compute_ngram_ids` (`NGE:545-617`).

### 2.1 Hash parameters (load from the checkpoint)

- `layer_multipliers` `[3]` int64: `m[0]` multiplies the current token, `m[1]` the token at t-1, `m[2]` the token at t-2 (`OPS:68`, `OPS:95`; `NGE:608-612`).
- `ngram_heads_vocab_sizes` `[16]` int64 (`size[h]`) and `ngram_heads_offsets` `[16]` int64 (`off[h]`).
- All three are persistent buffers. The checkpoint values **overwrite** the computed ones on load (`NGE:674-706`). **Use the checkpoint tensors.** For reference (and as a sanity assert), the way they are generated:
  - Multipliers (`NGE:325-342`): `max_mult = (2^63-1) // vocab_size`, `half = max(1, max_mult//2)`, `base = seed + 10007*ple_dense_layer_id` (seed = `config.seed`, default 1234, `NGE:402`). For `i` in 0..2: `m[i] = 2*(splitmix64(base + 0x9E3779B97F4A7C15*(i+1)) % half) + 1`. splitmix64 is defined at `NGE:274-280` (all ops mod 2^64). This needs `config.vocab_size`, which I was not given, so I did not reproduce the values. The multipliers are odd and `< (2^63-1)/vocab_size`.
  - Sizes/offsets (`NGE:344-362`): `size[h]` = the `(16*ple_dense_layer_id + h + 1)`-th prime strictly greater than `ngram_vocab_size_base - 1`. Offsets are the exclusive prefix sum. With dense id 0 I computed locally:
    - sizes = `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`
    - offsets = `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]`
    - total = 160003086. Padded to a multiple of 512 → **160003584** rows (`NGE:426-427`). 160003584 / 128 = **1250028** = the checkpoint shard row count, which is consistent.

### 2.2 Which tokens feed the hash

Head `h` (0..15) has n-gram order `order(h) = h // 8 + 2` (`OPS:73`):
- heads **0..7 = bigram** heads (current token + t-1),
- heads **8..15 = trigram** heads (current + t-1 + t-2).

For a token at chunk position `cp` (0-based within its request's chunk), predecessors at `shift = 1, 2` are taken (`OPS:78-91`):
- if `cp >= shift`: from this step's `input_ids[t - shift]` (same request),
- else from `ngram_context[req, CTX - shift + cp]` (i.e. shift 1 at cp=0 → col 1; shift 2 at cp=0 → col 0; shift 2 at cp=1 → col 1).

### 2.3 EOS boundary handling (`OPS:77`, `OPS:92-94`)

Walk shifts from newest to oldest with a flag `crossed = false`:
```
for shift in 1..2:
    cand = token at t-shift (as above, EOS if before sequence start)
    if crossed: cand = EOS
    crossed |= (cand == EOS)
```
So once an EOS is seen at t-1, the token at t-2 is replaced by EOS. N-grams never reach back across an EOS. **The current token being EOS does not affect its own predecessors** (`crossed` starts false and the current token is not tested). This matches the CPU reference (`NGE:510-543`): the "previous EOS" there is exclusive of the current position (`NGE:518-526`), and a predecessor is valid iff `position_in_segment >= shift`.

At sequence start, missing predecessors are EOS (from `ngram_context`, `MS:85-96`). EOS gets no special multiplier: it is hashed as the token value 248044.

### 2.4 Hash and modulo (`OPS:64-69`, `OPS:95-105`)

All in **int64 with two's-complement wraparound**:
```
mixed[h] = int64(tok[t]) * m[0]                       for all h
mixed[h] ^= int64(cand1) * m[1]                       for all h   (order(h) > 1)
mixed[h] ^= int64(cand2) * m[2]                       for h >= 8  (order(h) > 2)
r = mixed[h] % size[h]            # C/Triton truncated remainder (sign of dividend)
if r < 0: r += size[h]            # = torch.remainder / Python floor-mod semantics
id[h] = r + off[h]
```
- C++ implementation: do the multiply in `uint64_t` and reinterpret as `int64_t` (signed overflow is UB in C++). XOR as int64, then `%` with the negative fix-up. For valid token ids `0 <= tok < vocab_size`, each product is `< 2^63` because of how the multipliers are chosen, so `mixed >= 0` in practice. The fix-up still matters for robustness (comment `OPS:102`, "Hash products may overflow int64").
- The XOR order does not matter (XOR is commutative).
- Output layout: `ids[t, h]`, `[T, 16]` int64, head-major (`OPS:108-112`). Ids are **global row indices** into the single logical table (offset already added). Range: `0 <= id < 160003086`.

**Flag:** `MODEL:187`, `MODEL:650-656` (a local perf patch, `QPERF_EMPTY_SLOTS=1`) allows `-1` token ids in draft slots. Those `-1` values still go into the PLE hash (no clamp is applied to `input_ids` passed to PLE). The resulting ids remain in range thanks to the remainder fix-up, and the outputs at those positions are discarded. Not needed for a clean engine.

---

## 3. Embedding lookup: 128 shards → one table → 2048-vector

- Logical table `TBL` has `org_vocab_size = 160003584` rows × `HD=128` bf16 (`NGE:426-427`, `NGE:473-484`; `num_embeddings = padded_vocab_size`, `embedding_dim = head_dim`).
- Checkpoint `ple.ple_embedding.ngram_embedding.shard_i.weight` (i = 0..127), each `[1250028, 128]` bf16. `shard_size = ceil(org_vocab_size / split_ngram_parts) = 1250028` (`NGE:689-691`). Shard `i` holds logical rows `[i*1250028, i*1250028 + rows_i)` (`NGE:718-722`, copy at `CPLE:51-95`). Here every shard has exactly 1250028 rows.
  - Global row `r` → shard `r // 1250028`, local row `r % 1250028` (also `NGE:159-160` for the disk path).
  - The checkpoint keys `hashstats_*` and `token_lookup` are ignored (`NGE:694-696`, `MODEL:822-826`).
- Lookup: `F.embedding(ids[T,16], TBL)` → `[T,16,128]`, then `.flatten(-2)` → `[T, 2048]` (`NGE:646-649`, `CNGE:283-284`). So **`emb[t, h*128 + d] = TBL[ids[t,h], d]`**: plain concatenation in head order 0..15 (bigram heads first, then trigram heads).
- **No scaling, no sum, no norm.** For the bf16 (unquantized) table, `dequantize` is the identity (`CNGE:359-366`, called at `PL:456`). (FP8/NVFP4 variants would multiply by scales, `CNGE:413-424`, `CNGE:577-624`. These are not used for the bf16 checkpoint.)
- `emb` is bf16 (exact copies of table rows).
- Size note: the full table is 160003584 × 128 × 2 B ≈ 40.96 GB. vLLM can keep it on device, in pinned host memory (UVA), or on disk (`NGE:437-449`). All of these give the same values.

---

## 4. Key / value projections

- `kv_proj` is a `MergedColumnParallelLinear(E=2048 → [C=8192, H=2048])`, no bias, bf16, not TP-split (`PL:120-128`).
- Checkpoint mapping (`MODEL:176-177`): `ple.key_proj.weight [8192,2048]` → output rows 0..8191 and `ple.value_proj.weight [2048,2048]` → output rows 8192..10239.
- `key = emb @ Wk^T` → `[T, 8192]` bf16; `val = emb @ Wv^T` → `[T, 2048]` bf16 (`PL:457-458`). Standard bf16 GEMM (fp32 accumulation, a single rounding to bf16 on output). vLLM may route these through a "skinny GEMM" for small M (`MODEL:907`, `low_latency_gemm.py:577-620`). That changes only the accumulation order.
- `key` is per stream: stream `s` uses `key[:, s*2048:(s+1)*2048]`. `val` has **only 2048 channels and is shared by all 4 streams** (`OPS:230`: the value is loaded at `lanes`, with no stream offset).

---

## 5. Gate and norms (`_ple_gate_kernel`, `OPS:184-239`)

Grid: one program per (token `t`, stream `s`) (`OPS:262`). Lanes `i = 0..2047`, global channel `c = s*2048 + i` (`OPS:206`). `bf16(·)` = round-to-nearest-even to bf16. Everything else is fp32.

Norm weights (`ple.norm_key/norm_query/norm_conv.weight`, `[8192]` bf16) are **Gemma-style `(1 + w)`** and **grouped per stream (group size H=2048)**:
- Module definition: `Qwen4ExpPLEGroupedNorm(hidden=8192, eps=rms_norm_eps, group_size=hidden_size=2048)` (`PL:129-137`), with weights initialized to zeros and multiplied as `1.0 + w` (`PL:55`, `PL:69`). The kernel does the same thing (`OPS:218-219`, `OPS:234`). All three norms use `norm_key.eps` = `rms_norm_eps` = 1e-6 (`PL:466`).

Per (t, s):
```
k_i  = f32(key[t, c])                       # bf16 -> f32
q_i  = f32(X[t, c])                         # the residual stream itself is the "query"
k_n_i = bf16( k_i * rsqrt( sum_i(k_i^2)/2048 + eps ) * (1 + f32(nk[c])) )     # OPS:218
q_n_i = bf16( q_i * rsqrt( sum_i(q_i^2)/2048 + eps ) * (1 + f32(nq[c])) )     # OPS:219
p_i   = bf16( f32(k_n_i) * f32(q_n_i) )                                       # OPS:220
dot   = f32( bf16( sum_i f32(p_i) ) )                                         # OPS:221
d     = f32( bf16( dot / sqrt(2048.0f) ) )                                    # OPS:222-223
sgn   = d<0 ? -1 : (d>0 ? +1 : 0)                                             # OPS:224-225
mag   = bf16( sqrt( max(|d|, 1e-6) ) )                                        # OPS:226
g     = f32( bf16( sigmoid( sgn * f32(mag) ) ) )                              # OPS:227-228
v_i   = f32(val[t, i])                       # same value vector for every stream s
gated_i = bf16( g * v_i )                                                     # OPS:231
gf_i  = f32(gated_i)
cin_i = bf16( gf_i * rsqrt( sum_i(gf_i^2)/2048 + eps ) * (1 + f32(ncw[c])) )  # OPS:234, stored to a bf16 buffer (OPS:239, PL->ple_gate allocates empty_like(hidden), OPS:260-261)
```
Outputs: `gated[t, c]` (bf16, `[T,8192]`) and `cin[t, c]` (bf16, `[T,8192]`, the conv input) (`OPS:238-239`).

Notes:
- The order inside the norm: `x * rsqrt(mean+eps)` first, then `* (1+w)`, all in fp32 (`OPS:218`; same as eager `PL:68-69`).
- `sqrt(2048.0)` is computed in fp32 (`tl.sqrt(float(H))`, `OPS:222`).
- If `d == 0` exactly, then `sgn = 0` and `g = sigmoid(0) = 0.5`. For `0 < |d| < 1e-6` the magnitude floors at `bf16(1e-3)`.
- `g` is a single scalar per (token, stream): a signed-sqrt-compressed, scaled cosine-like similarity between the normalized key and the normalized residual stream.
- The reduction order of the 2048-wide `tl.sum`s is implementation-defined (a tree in Triton). Bit-exact reproduction is not guaranteed. Expect bf16-ULP differences.

---

## 6. Dilated short convolution + residuals (`_ple_conv_kernel`, `OPS:283-453`; dispatch `PL:216-430`)

### 6.1 What is convolved

- Input sequence: `cin` (the norm_conv output, bf16 `[T, 8192]`) (`PL:459-477`: `conv_input`).
- Depthwise (`groups=8192`) causal conv with `kernel=4`, `dilation=3`, left padding `S=9`, no bias (`PL:138-147`). Weights `w[c,k] = conv1d.weight[c,0,k]`, cast to bf16 (`PL:411`, `PL:429`), read as fp32 in the kernel (`OPS:396-400`).
- For the token at absolute position `p` of the sequence, channel `c`:
```
acc  = sum_{k=0..3} f32(w[c,k]) * f32(cin[p - 9 + 3k, c])     # fp32, k = 0,1,2,3 in that order (OPS:376-401)
                                                               # taps: p-9, p-6, p-3, p (k=3 is the current token)
conv = f32( bf16(acc) )                                        # OPS:404
y    = bf16( conv * sigmoid(conv) )                            # SiLU, OPS:405-406
```
  `cin` at positions `< 0` (before the start of the sequence) is **0** (zero initial state, section 6.3).
  Derivation of the taps: `h = j + D*k` with `j` = chunk position. If `h <= S-1` the tap comes from state slot `h`, otherwise from the input at chunk index `h - S` (`OPS:377-395`). State slot `i` holds `cin[p0 - 9 + i]` (section 6.3). Both cases reduce to `cin[p - 9 + 3k]`.

### 6.2 Residual additions (fused path, `PL:477`, `OPS:407-430`)

The non-sequence-parallel path calls `_short_conv(conv_input, gated_output, outer_residual=hidden_states)` (`PL:477`). In the kernel, `residual` = `gated` and `outer_residual` = `X`:
```
tmp = bf16( gated[t,c] + y[t,c] )            # bf16 + bf16 -> bf16  (OPS:417)
out[t,c] = bf16( f32(X[t,c]) + f32(tmp) )    # stored into the gated buffer (OPS:423, OPS:426-430)
```
The layer returns this buffer (`PL:478`), shape `[T, 8192]` bf16, and it becomes the new residual state (section 0). Order: **first the conv output is added to gated, rounded to bf16, then the residual X is added and rounded**.

- Flag (minor): `residual + conv_output` is a bf16+bf16 add in Triton (`OPS:417`). I take it to be computed in fp32 and rounded once to bf16. In theory there is double rounding, which is negligible.
- The sequence-parallel path (`PL:468-475`) computes `gated += conv` (bf16), then `gated += X` (bf16). That is the same order and the same rounding points. It is not needed here.
- When there is no attention metadata (profiling), the conv is skipped and only `gated + X` is returned (`PL:384-399`). This is irrelevant for inference.

### 6.3 Conv state per sequence

- State = the last `S = 9` conv **inputs** (`cin` rows), per channel: `[9, 8192]` (plus extra slots for speculation, below). The dtype is the model dtype (bf16) unless `mamba_cache_dtype` overrides it (`PL:187-190`). Assume bf16. Shapes: `PL:192-198`, `MODEL:957-976` (`conv_kernel = S+1 = 10`, plus `num_spec`). The kernel views it as `[slot, channel, window]` (`PL:407-410`).
- Semantics: after the sequence has processed `n` tokens, `state[i] = cin[n - 9 + i]` for `i = 0..8`, oldest first. Positions `< 0` are zeros.
- **New sequence / no initial state:** state reads are masked to 0 when `has_initial_states` is false (`OPS:360-371`, `OPS:379-383`). The written-back state also takes zeros from the "old state" part (`OPS:506-520`). This is equivalent to zero left-padding (`padding=9` of the module, `PL:143`).

**Prefill / multi-token chunk without speculation** (`mode="prefill"`, `OPS:330-342`; write-back `OPS:456-537`, `OPS:636-659`):
- Every token of the chunk reads the **old** state (the write-back is a separate kernel launched afterwards, comment `OPS:456`).
- Write-back with `qlen = L`: `new_state[i] = (L+i <= 8) ? old_state[L+i] : cin_chunk[L+i-9]` for i = 0..8 (`OPS:499-537`). So the new state is the last 9 inputs of (old window ++ chunk).

**Single-token decode** (`mode="decode"`, `OPS:327-332`, `OPS:432-453`): output as above, then shift left by one and append the current `cin`: `state[i] = state[i+1]` for i < 8, `state[8] = cin[t]`. If there is no initial state, the shifted-in values are 0 (`OPS:442-446`).

**Speculative verification** (`mode="spec"`, `PL:246-270`; `OPS:348-353`, `OPS:493-499`, `OPS:509-537`):
- The state window has `S + spec_query_len - 1` slots (`OPS:560-564`). `PL:413-422` uses the last `S + num_spec_tokens` slots of the cache. Each request has a read offset `slot_off = clamp(num_accepted_tokens - 1, 0, spec_query_len - 1)` (`OPS:351-353`). The current window is `state[slot_off .. slot_off+8]`.
- Outputs for the qlen tokens of the chunk: the same formula. Taps `h <= 8` read `state[h + slot_off]` (`OPS:380`), the rest read chunk inputs.
- Write-back (shift = 1, `OPS:499`): `new_state[i] = old_state[slot_off + 1 + i]` for `i <= 7`, and `new_state[i] = cin_chunk[i - 8]` for `8 <= i < 8 + qlen` (`OPS:511-537`). Slots `>= 8+qlen` are left untouched (`OPS:515`). Net effect: `new_state[i] = cin[q_start - 8 + i]` for `i = 0 .. 7+qlen`, i.e. the 8 inputs before the chunk followed by **all** qlen chunk inputs (drafts included).
- On the next step, `num_accepted_tokens = a` selects `slot_off = a-1`, so the window is `new_state[a-1 .. a+7] = cin[q_start + a - 9 .. q_start + a - 1]`. That is the 9 inputs ending at the last **accepted** chunk token. This is the implicit rollback.
- **Engine-equivalent simple rule:** keep the per-sequence history of committed `cin` rows. After verifying a chunk of `qlen` inputs `[last_sampled, d1..dk]`, commit only the first `a` rows, where `a` = number of chunk tokens accepted (the first input token counts as accepted, so `1 <= a <= qlen`). The PLE state for the next step = the last 9 committed rows.
- **Flag:** the exact definition of `num_accepted_tokens` (and the value used for the first spec step after a prefill) comes from vLLM's scheduler and short-conv metadata builder (`vllm/v1/attention/backends/short_conv_attn.py`), which is **not present** in the local tree. The derivation above assumes vLLM's usual Mamba convention: `num_accepted_tokens = 1 + accepted drafts`, and 1 when the previous step was not a spec step, so `slot_off = 0` reads a state laid out as `[0..8]`. With the simple rule above, the engine does not need this detail.
- In spec mode the state is read whenever the slot is valid, ignoring `has_initial_states` (`OPS:364-368`). This means a spec chunk on a fresh sequence would read whatever is in the slot. A clean engine must zero the state at sequence start.

### 6.4 Rounding summary for the conv/residual part

| value | precision |
|---|---|
| `cin` (conv input) and the state | bf16 |
| `w` | bf16 (read as f32) |
| `acc` (tap sum) | f32, then rounded to bf16 **before** SiLU |
| SiLU output `y` | computed in f32 from the bf16 conv value, rounded to bf16 |
| `gated + y` | bf16 |
| `X + (gated + y)` | f32 add, rounded to bf16 (final output) |

---

## 7. Full rounding map (whole layer)

| step | value | dtype / rounding | ref |
|---|---|---|---|
| ids | int64 hash | exact int64 wraparound | OPS:64-105 |
| emb | table rows | bf16 (exact copy, no scale) | NGE:649, CNGE:359-366 |
| key, val | GEMM | f32 accumulate → bf16 | PL:457-458 |
| k_n, q_n | normed key/query per stream | f32 math → bf16 | OPS:218-219 |
| p_i | elementwise product | bf16 | OPS:220 |
| dot | sum of products | f32 sum → bf16 | OPS:221 |
| d | dot / sqrt(2048) | f32 → bf16 | OPS:222-223 |
| mag | sqrt(max(\|d\|,1e-6)) | f32 → bf16 | OPS:226 |
| g | sigmoid(sign·mag) | f32 → bf16 | OPS:227-228 |
| gated | g·val | f32 → bf16 | OPS:231 |
| cin | norm_conv(gated) | f32 → bf16 (on store) | OPS:234,239 |
| conv acc | 4-tap sum | f32 → bf16 | OPS:401-404 |
| y | SiLU | f32 → bf16 | OPS:405-406 |
| tmp | gated + y | bf16 | OPS:417 |
| out | X + tmp | f32 → bf16 | OPS:423,426-430 |

---

## 8. Reference pseudo-code (single sequence)

```
# persistent per sequence: tok_hist (committed token ids), conv_hist[9][8192] bf16 (zeros at start)
def ple_forward(X[L][8192] bf16, chunk_ids[L], p0):     # p0 = absolute position of chunk_ids[0]
    tokseq = lambda p: chunk_ids[p-p0] if p >= p0 else (tok_hist[p] if p >= 0 else EOS)
    for j in 0..L-1:
        p = p0 + j
        c0 = tokseq(p); c1 = tokseq(p-1); c2 = tokseq(p-2)
        if c1 == EOS: c2 = EOS
        for h in 0..15:
            mixed = i64(c0)*m[0] ^ i64(c1)*m[1]              # wraparound
            if h >= 8: mixed ^= i64(c2)*m[2]
            r = mixed % size[h]; if r < 0: r += size[h]
            id[j][h] = r + off[h]
        emb[j] = concat_{h=0..15} TBL[id[j][h]]              # 2048 bf16
    key = bf16(emb @ Wk^T); val = bf16(emb @ Wv^T)
    for j, s: gated[j][s], cin[j][s] = gate(...)             # section 5
    window = conv_hist ++ cin                                # 9 + L rows; window[9+j] = cin[j]
    for j, c:
        acc = sum_k f32(w[c][k]) * f32(window[j + 3k][c])    # k = 0..3 ; window[j+9] is the current token
        y = bf16(silu(f32(bf16(acc))))
        out[j][c] = bf16(f32(X[j][c]) + f32(bf16(gated[j][c] + y)))
    # commit: for prefill/decode, all L rows; for spec verify, only the first `a` accepted rows
    conv_hist = last 9 rows of (conv_hist ++ cin[0:committed])
    return out                                               # replaces the residual state
```

---

## 9. Open points / ambiguities (explicitly flagged)

1. **`config.vocab_size` / `config.seed`** were not provided, so the multiplier values cannot be checked. Use the checkpoint `layer_multipliers` (they override the computed ones, `NGE:697-706`). Sizes and offsets were verified (section 2.1).
2. **`num_accepted_tokens` semantics** for the spec conv-state rollback come from a vLLM file absent locally (section 6.3). The "commit the first `a` rows" engine rule avoids depending on it.
3. **bf16 + bf16 add in Triton** (`OPS:417`): assumed to be a single bf16 rounding of the exact sum.
4. **Reduction order** of all `tl.sum` and GEMM accumulations is not specified. Expect small bf16 differences against vLLM, not bit-exactness.
5. **Conv state dtype**: bf16 assumed (`mamba_cache_dtype` = auto). A different cache dtype would round `cin` differently when it is read back from the state.
6. **`-1` draft tokens** (local `QPERF_EMPTY_SLOTS` patch, `MODEL:187`, `MODEL:650-656`) are hashed as-is. This only affects discarded positions.
7. The n-gram id computation uses only `input_ids`/context, **not** positions. Multimodal/`inputs_embeds` paths still need raw ids (`MODEL:880`). That is not relevant for text.
