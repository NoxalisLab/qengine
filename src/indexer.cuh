// QSA indexer (spec qsa.md section 4): beyond 2051 tokens each full-attention layer attends to the
// 512 groups of 4 tokens whose compressed indexer key scores highest, plus the open group's tail.
// Up to 2051 tokens every group is selected and attention is exactly dense, so the indexer only
// keeps its caches up to date.
//
// Every GPU computes the indexer in full (one key head, 4 query heads, 640 projection rows): the
// inputs are replicated, so all GPUs select the same blocks without any exchange.
#pragma once

constexpr int IDX_R = 4, IDX_KBLK = 512, IDX_D = 128, IDX_HQ = 4, IDX_ROWS = IDX_HQ * IDX_D + IDX_D;  // 640
constexpr int IDX_DENSE_MAX = IDX_KBLK * IDX_R + IDX_R - 1;  // 2051: sequences up to this length attend densely

// Raw indexer keys (un-normed, un-roped) of this step's tokens -> kraw[pos] (one row of 128 per position).
// src: projection output, raw key of token t at src[t*ld + 512].
__global__ void k_idx_store(const bf16* __restrict__ src, int ld, bf16* __restrict__ kraw, const int* __restrict__ pos,
                            const int* __restrict__ slot, int maxlen) { pdl_enter();
    int t = blockIdx.x, d = threadIdx.x;
    kraw[cache_row(slot, t, maxlen, pos) * IDX_D + d] = src[(size_t)t * ld + IDX_HQ * IDX_D + d];
}

// Compressed key of every group completed by this step (token at p = 4g+3), spec 4.2:
// pooled = bf16(sum of the 4 raw keys / 4) -> Gemma RMSNorm (bf16) -> NeoX RoPE at position 4g on
// dims 0..63 (bf16). grid T, 128 threads.
__global__ void k_idx_compress(const bf16* __restrict__ kraw, bf16* __restrict__ kc, const int* __restrict__ pos,
                               const bf16* __restrict__ w, const bf16* __restrict__ rope, float eps,
                               const int* __restrict__ slot, int maxlen) { pdl_enter();
    int t = blockIdx.x, d = threadIdx.x, p = pos[t];
    if ((p + 1) % IDX_R) return;
    int g = p / IDX_R;
    const size_t sb = (size_t)(slot ? slot[t] : 0) * maxlen;  // this sequence's first cache row
    kraw += sb * IDX_D; kc += sb / IDX_R * IDX_D;
    __shared__ float sh[32];
    __shared__ float rot[64];
    const bf16* r = kraw + (size_t)g * IDX_R * IDX_D;
    float x = ((b2f(r[d]) + b2f(r[IDX_D + d])) + b2f(r[2 * IDX_D + d])) + b2f(r[3 * IDX_D + d]);
    x = rb(x / IDX_R);
    float ss = block_sum(x * x, sh);
    float v = x * rsqrtf(ss / IDX_D + eps) * (1.f + b2f(w[d]));
    bf16* y = kc + (size_t)g * IDX_D;
    if (d < 64) rot[d] = rb(v);
    else y[d] = f2b(v);
    __syncthreads();
    if (d < 32) {
        const bf16* cs = rope + (size_t)(g * IDX_R) * 64;
        float c = b2f(cs[d]), s = b2f(cs[32 + d]), a = rot[d], b = rot[d + 32];
        y[d] = f2b(a * c - b * s);
        y[d + 32] = f2b(b * c + a * s);
    }
}

// Scores of the visible compressed blocks for each token of the step (spec 4.3):
// score(t, g) = sum over the 4 query heads of max(0, q_h . kc_g), fp32. Only tokens past the dense
// limit need them. q: [T][4][128] (normed, roped). grid (IDX_SCORE_BLOCKS, T), 256 threads; each warp
// strides over the blocks (a fixed grid, so the launch can live in a CUDA graph and costs nothing
// while the sequence is short).
constexpr int IDX_SCORE_BLOCKS = 96;
__global__ void k_idx_score(const bf16* __restrict__ q, const bf16* __restrict__ kc, const int* __restrict__ pos,
                            float* __restrict__ score, int maxV, const int* __restrict__ slot) { pdl_enter();
    int t = blockIdx.y, p = pos[t];
    if (p + 1 <= IDX_DENSE_MAX) return;
    kc += (size_t)(slot ? slot[t] : 0) * maxV * IDX_D;  // maxV = MAXLEN / 4 compressed rows per sequence
    const int V = (p + 1) / IDX_R, lane = threadIdx.x & 31;
    const bf16* qt = q + (size_t)t * IDX_HQ * IDX_D;
    float qv[IDX_HQ][4];
    for (int h = 0; h < IDX_HQ; h++) for (int i = 0; i < 4; i++) qv[h][i] = b2f(qt[h * IDX_D + lane + 32 * i]);
    for (int g = blockIdx.x * 8 + (threadIdx.x >> 5); g < V; g += gridDim.x * 8) {
        const bf16* k = kc + (size_t)g * IDX_D;
        float kv[4];
        for (int i = 0; i < 4; i++) kv[i] = b2f(k[lane + 32 * i]);
        float s = 0.f;
        for (int h = 0; h < IDX_HQ; h++) {
            float dot = 0.f;
            for (int i = 0; i < 4; i++) dot += qv[h][i] * kv[i];
            dot = warp_sum(dot);
            s += fmaxf(dot, 0.f);
        }
        if (lane == 0) score[(size_t)t * maxV + g] = s;
    }
}

// Top-512 blocks per token (spec 4.4). Scores are >= 0, so their bit patterns order like the values:
// radix-select the 512th largest key, then keep every block above it and the lowest-numbered blocks
// equal to it. sel[t][0..512): selected block ids (order irrelevant to the attention result).
// grid T, 1024 threads.
__global__ void __launch_bounds__(1024) k_idx_topk(const float* __restrict__ score, const int* __restrict__ pos,
                                                   int* __restrict__ sel, int maxV) { pdl_enter();
    int t = blockIdx.x, p = pos[t];
    if (p + 1 <= IDX_DENSE_MAX) return;
    const int V = (p + 1) / IDX_R;
    const unsigned* key = (const unsigned*)(score + (size_t)t * maxV);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int need;  // how many keys equal to the current prefix are still to take
    if (threadIdx.x == 0) { prefix = 0; mask = 0; need = IDX_KBLK; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < V; g += blockDim.x) {
            unsigned k = key[g];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, b = 255;
            for (; b > 0; b--) { if (acc + (int)hist[b] >= need) break; acc += hist[b]; }
            need -= acc;
            prefix |= (unsigned)b << shift;
            mask |= 255u << shift;
        }
        __syncthreads();
    }
    // prefix = the 512th largest key; need = how many of the keys equal to it are taken (lowest blocks first)
    const unsigned thr = prefix;
    __shared__ int n_gt, n_eq;
    __shared__ int wsum[32];
    if (threadIdx.x == 0) { n_gt = 0; n_eq = 0; }
    __syncthreads();
    int* out = sel + (size_t)t * IDX_KBLK;
    const int gt_cap = IDX_KBLK - need;
    for (int base = 0; base < V; base += blockDim.x) {
        int g = base + threadIdx.x;
        unsigned k = g < V ? key[g] : 0u;
        bool gt = g < V && k > thr, eq = g < V && k == thr;
        // block-wide exclusive prefix counts of gt and eq, in block order (lowest index first)
        unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        unsigned lt = (1u << lane) - 1;
        if (lane == 0) wsum[warp] = (__popc(bg) << 16) | __popc(be);
        __syncthreads();
        int off_g = 0, off_e = 0;
        for (int w = 0; w < warp; w++) { off_g += wsum[w] >> 16; off_e += wsum[w] & 0xffff; }
        int rg = n_gt + off_g + __popc(bg & lt), re = n_eq + off_e + __popc(be & lt);
        if (gt) out[rg] = g;
        if (eq && re < need) out[gt_cap + re] = g;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tg = 0, te = 0;
            for (int w = 0; w < (int)blockDim.x / 32; w++) { tg += wsum[w] >> 16; te += wsum[w] & 0xffff; }
            n_gt += tg; n_eq += te;
        }
        __syncthreads();
    }
}

// Cache row attended at index j by a token at position p (n = p + 1 tokens visible).
// Dense (n <= 2051): row j. Sparse: the 512 selected groups expanded to their 4 tokens, then the
// open group's tail [4V, n).
__device__ __forceinline__ int qsa_row(const int* __restrict__ sel, int n, int j) {
    if (!sel) return j;
    if (j < IDX_KBLK * IDX_R) return sel[j / IDX_R] * IDX_R + j % IDX_R;
    return (n / IDX_R) * IDX_R + (j - IDX_KBLK * IDX_R);
}
__device__ __forceinline__ int qsa_count(int n) {
    return n <= IDX_DENSE_MAX ? n : IDX_KBLK * IDX_R + n % IDX_R;
}
