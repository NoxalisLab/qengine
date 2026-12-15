// Model-specific kernels: hyper-connections, MoE, Gated DeltaNet, PLE, embedding.
// Rounding points follow engine/spec/*.md (derived from the reference implementation).
#pragma once
#include "kernels.cuh"

constexpr int H = 2048;        // hidden size
constexpr int HC = 4;          // hyper-connection streams
constexpr int HH = H * HC;     // multi-stream width 8192
constexpr int HC_R = 256;      // hc_lowrank

// V rows into the KV cache at the tokens' positions: cache row p = [kv0: K(256) V(256) | kv1: K V ...]
// for the nkv KV heads held by this GPU.
__global__ void k_store_v(const bf16* __restrict__ v, int ldv, bf16* __restrict__ kv, const int* __restrict__ pos, int nkv,
                          const int* __restrict__ slot = nullptr, int maxlen = 0) { pdl_enter();
    int t = blockIdx.x;
    const size_t r = cache_row(slot, t, maxlen, pos);
    for (int i = threadIdx.x; i < nkv * 256; i += blockDim.x)
        kv[r * nkv * 512 + (i / 256) * 512 + 256 + (i % 256)] = v[(size_t)t * ldv + i];
}

// fp32 -> bf16 (one rounding), used after a cross-GPU sum of partial outputs.
__global__ void k_f2b(const float* __restrict__ x, bf16* __restrict__ y, int n) { pdl_enter();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2b(x[i]);
}

// ---------------------------------------------------------------------------------------------
// Embedding: S0 = [e;e;e;e] (spec hc §1.4)
// ---------------------------------------------------------------------------------------------
__global__ void k_embed(const bf16* __restrict__ table, const int* __restrict__ ids, bf16* __restrict__ S) { pdl_enter();
    int t = blockIdx.x;
    const bf16* e = table + (size_t)ids[t] * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        bf16 v = e[i];
#pragma unroll
        for (int s = 0; s < HC; s++) S[(size_t)t * HH + s * H + i] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// Grouped Gemma RMSNorm per stream (spec hc §1.2a): y = x*r; y = y + y*w; xn = bf16(y).
// grid (HC, T), 256 threads.
// ---------------------------------------------------------------------------------------------
__global__ void k_hc_norm(const bf16* __restrict__ S, const bf16* __restrict__ w, bf16* __restrict__ xn, float eps) { pdl_enter();
    int s = blockIdx.x, t = blockIdx.y;
    const bf16* x = S + (size_t)t * HH + s * H;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { float v = b2f(x[i]); ss += v * v; }
    ss = block_sum(ss, sh);
    float r = rsqrtf(ss / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float y = b2f(x[i]) * r;
        y = fmaf(y, b2f(w[s * H + i]), y);
        xn[(size_t)t * HH + s * H + i] = f2b(y);
    }
}

// low = bf16(silu(fp32(d)/HC)) for the 256 low-rank outputs (d already bf16). grid T.
__global__ void k_hc_silu(const bf16* __restrict__ d, int ldd, bf16* __restrict__ low) { pdl_enter();
    int t = blockIdx.x, i = threadIdx.x;  // 256 threads
    float z = b2f(d[(size_t)t * ldd + i]) * (1.f / HC);
    low[(size_t)t * HC_R + i] = f2b(z * sigmoidf_(z));
}

// u[j] = bf16( (sum_s sigmoid(g[s*H+j]) * xn[s*H+j]) / HC ), streams accumulated in order. grid T.
// grid (H/256, T), 256 threads: one output element per thread.
__global__ void k_hc_gate_mix(const bf16* __restrict__ g, const bf16* __restrict__ xn, bf16* __restrict__ u) { pdl_enter();
    int t = blockIdx.y;
    {
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < HC; s++)
            acc += sigmoidf_(b2f(g[(size_t)t * HH + s * H + j])) * b2f(xn[(size_t)t * HH + s * H + j]);
        u[(size_t)t * H + j] = f2b(acc / HC);
    }
}

// HC low-rank activation, up projection and gate mix in one kernel (decode steps, M <= 8 rows):
// low = bf16(silu(d/HC)) as k_hc_silu (in shared memory), g row = the k_pgemv<M> dot product of each of
// the 4 stream rows of a channel (same per-lane order, escapes, warp_sum; rounded to bf16 as stored),
// then u = bf16(sum_s sigmoid(g_s) * xn_s / HC) in stream order as k_hc_gate_mix. Same bits.
// grid H/2 blocks of 256 threads: warp w -> channel 2*block + w/4, stream w%4.
template <int M>
__global__ void __launch_bounds__(256) k_hc_up_mix(PW W, const bf16* __restrict__ d, int ldd, const bf16* __restrict__ xn,
                                                   bf16* __restrict__ u) { pdl_enter();
    __shared__ __align__(16) bf16 low[M][HC_R];
    __shared__ float gs[8][M];
    for (int idx = threadIdx.x; idx < M * HC_R; idx += 256) {
        const int m = idx / HC_R, i = idx % HC_R;
        float z = b2f(d[(size_t)m * ldd + i]) * (1.f / HC);
        low[m][i] = f2b(z * sigmoidf_(z));
    }
    __syncthreads();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, jj = blockIdx.x * 2 + (w >> 2), st = w & 3;
    const int row = st * H + jj, K = W.K;  // K == HC_R
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * K);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (K / 2));
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    constexpr int U = 4;
    for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int q = 0; q < U; q++) { int i = i0 + 32 * q; if (i < K / 8) { sv[q] = __ldg(s2 + i); nv[q] = __ldg(n4 + i); } }
#pragma unroll
        for (int q = 0; q < U; q++) {
        const int i = i0 + 32 * q; if (i >= K / 8) break;
        float wv[8];
        x12_unpack8(sv[q], nv[q], W.base, wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(&low[m][i * 8]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(wv[2 * j], b.x, fmaf(wv[2 * j + 1], b.y, acc[m]));
            }
        }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(low[m][c]), acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; m++) { float v = warp_sum(acc[m]); if (lane == 0) gs[w][m] = b2f(f2b(v)); }
    __syncthreads();
    if (threadIdx.x < 2 * M) {
        const int c = threadIdx.x / M, m = threadIdx.x % M, j = blockIdx.x * 2 + c;
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < HC; q++) a += sigmoidf_(gs[c * 4 + q][m]) * b2f(xn[(size_t)m * HH + q * H + j]);
        u[(size_t)m * H + j] = f2b(a / HC);
    }
}
// Same result as k_hc_up_mix (bit for bit), one warp per channel for its 4 stream rows (K == HC_R == 256:
// one 8-weight group per lane, as the single iteration of k_hc_up_mix's loop): the 4 rows' loads are in
// flight together and the low-rank activation is recomputed by 4x fewer blocks. grid H/8 blocks.
template <int M>
__global__ void __launch_bounds__(256) k_hc_up_mix_w(PW W, const bf16* __restrict__ d, int ldd, const bf16* __restrict__ xn,
                                                     bf16* __restrict__ u) { pdl_enter();
    __shared__ __align__(16) bf16 low[M][HC_R];
    __shared__ float gs[8][HC][M];
    for (int idx = threadIdx.x; idx < M * HC_R; idx += 256) {
        const int m = idx / HC_R, i = idx % HC_R;
        float z = b2f(d[(size_t)m * ldd + i]) * (1.f / HC);
        low[m][i] = f2b(z * sigmoidf_(z));
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, jj = blockIdx.x * 8 + w;
    uint2 sv[HC]; uint32_t nv[HC];
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const int row = q * H + jj;
        sv[q] = __ldg(reinterpret_cast<const uint2*>(W.sm + (size_t)row * HC_R) + lane);
        nv[q] = __ldg(reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (HC_R / 2)) + lane);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const int row = q * H + jj;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        float wv[8];
        x12_unpack8(sv[q], nv[q], W.base, wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(&low[m][lane * 8]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(wv[2 * j], b.x, fmaf(wv[2 * j + 1], b.y, acc[m]));
            }
        }
        for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
            uint32_t v = W.es[e]; float ev = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = fmaf(ev, b2f(low[m][c]), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) { float v = warp_sum(acc[m]); if (lane == 0) gs[w][q][m] = b2f(f2b(v)); }
    }
    __syncwarp();
    if (lane < M) {
        const int m = lane;
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < HC; q++) a += sigmoidf_(gs[w][q][m]) * b2f(xn[(size_t)m * HH + q * H + jj]);
        u[(size_t)m * H + jj] = f2b(a / HC);
    }
}
// Prompt chunks: the HC up projection's fp32 panel sums tmp [T][HH] (x12 panel_gemm, one slice), then per
// output channel j the 4 stream rows: the row's escapes added in order (as x12 finish_dense), rounded to bf16
// (as k_f2b_rows), then u = bf16(sum_s sigmoid(g_s) * xn_s / HC) in stream order (as k_hc_gate_mix).
// Same bits, without the bf16 g buffer round trip. grid (H/256, T), 256 threads.
__global__ void k_hc_finish_gate(PW W, const float* __restrict__ tmp, const bf16* __restrict__ low,
                                 const bf16* __restrict__ xn, bf16* __restrict__ u) { pdl_enter();
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const int r = q * H + j;
        float v = tmp[(size_t)t * HH + r];
        for (int e = W.rp[r]; e < W.rp[r + 1]; ++e) {
            const uint32_t es = W.es[e];
            v = fmaf(x12_escape_value(es), b2f(low[(size_t)t * HC_R + (es >> 16)]), v);
        }
        acc += sigmoidf_(b2f(f2b(v))) * b2f(xn[(size_t)t * HH + q * H + j]);
    }
    u[(size_t)t * H + j] = f2b(acc / HC);
}
// Same combine from the fp32 sums (each rounded to bf16 first, as k_f2b / k_moe_final did): B[t*ldb + j],
// shared expert sh[t*ldb + j] (null: no shared term). Saves the separate rounding kernel.
__global__ void k_hc_combine_f(bf16* __restrict__ S, const float* __restrict__ B, int ldb, const float* __restrict__ sh,
                               const bf16* __restrict__ gam, const bf16* __restrict__ inj, int ld_inj, int ld_gam) { pdl_enter();
    int t = blockIdx.x;
    float a[HC];
#pragma unroll
    for (int s = 0; s < HC; s++) a[s] = 2.f * sigmoidf_(b2f(inj[(size_t)t * ld_inj + s]) / HC);
    float sg = sh ? sigmoidf_(b2f(gam[(size_t)t * ld_gam])) : 0.f;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float b = b2f(f2b(B[(size_t)t * ldb + j]));
        if (sh) b = b + sg * b2f(f2b(sh[(size_t)t * ldb + j]));
#pragma unroll
        for (int s = 0; s < HC; s++) {
            size_t o = (size_t)t * HH + s * H + j;
            S[o] = f2b(b2f(S[o]) + b * a[s]);
        }
    }
}
// k_hc_combine_f followed by the next module's k_hc_norm, one block per (stream, token): the stream's
// combine, then its RMS norm with the same per-thread partition and block_sum as k_hc_norm (same bits).
// grid (HC, T), 256 threads.
__global__ void k_hc_combine_norm(bf16* __restrict__ S, const float* __restrict__ B, int ldb, const float* __restrict__ sh,
                                  const bf16* __restrict__ gam, const bf16* __restrict__ inj, int ld_inj, int ld_gam,
                                  const bf16* __restrict__ nw, bf16* __restrict__ xn, float eps) { pdl_enter();
    const int s = blockIdx.x, t = blockIdx.y;
    __shared__ float shm[32];
    const float a = 2.f * sigmoidf_(b2f(inj[(size_t)t * ld_inj + s]) / HC);
    const float sg = sh ? sigmoidf_(b2f(gam[(size_t)t * ld_gam])) : 0.f;
    bf16* x = S + (size_t)t * HH + s * H;
    float ss = 0.f;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float b = b2f(f2b(B[(size_t)t * ldb + j]));
        if (sh) b = b + sg * b2f(f2b(sh[(size_t)t * ldb + j]));
        const bf16 o = f2b(b2f(x[j]) + b * a);
        x[j] = o;
        const float v = b2f(o); ss += v * v;
    }
    ss = block_sum(ss, shm);
    const float r = rsqrtf(ss / H + eps);
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float y = b2f(x[j]) * r;
        y = fmaf(y, b2f(nw[s * H + j]), y);
        xn[(size_t)t * HH + s * H + j] = f2b(y);
    }
}
// Combine (spec hc §1.2d): S[s] = bf16(S[s] + B32 * 2*sigmoid(inj[s]/HC)).
// B32 = fp32(B) or, for an MoE output, fp32(routed) + sigmoid(fp32(gam)) * fp32(shared).
// inj: bf16 injection logits, element (t, s) at inj[t*ld_inj + s]. grid T.
__global__ void k_hc_combine(bf16* __restrict__ S, const bf16* __restrict__ B, const bf16* __restrict__ shared,
                             const bf16* __restrict__ gam, const bf16* __restrict__ inj, int ld_inj, int ld_gam = 1) { pdl_enter();
    int t = blockIdx.x;
    float a[HC];
#pragma unroll
    for (int s = 0; s < HC; s++) a[s] = 2.f * sigmoidf_(b2f(inj[(size_t)t * ld_inj + s]) / HC);
    float sg = shared ? sigmoidf_(b2f(gam[(size_t)t * ld_gam])) : 0.f;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float b = b2f(B[(size_t)t * H + j]);
        if (shared) b = b + sg * b2f(shared[(size_t)t * H + j]);
#pragma unroll
        for (int s = 0; s < HC; s++) {
            size_t o = (size_t)t * HH + s * H + j;
            S[o] = f2b(b2f(S[o]) + b * a[s]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// MoE (spec hc §2). Router: softmax over 256 (fp32 from bf16 logits? see spec: kept fp32), top-8 by
// value with lower index winning ties, renormalised. One warp per token.
// ---------------------------------------------------------------------------------------------
// parity != 0 (steps of many rows): slots in top-k order, each GPU later takes the experts of its parity.
__global__ void k_router_topk(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts, int parity = 0) { pdl_enter();
    int t = blockIdx.x, lane = threadIdx.x;  // 32 threads
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = logits[(size_t)t * 256 + lane * 8 + i]; mx = fmaxf(mx, v[i]); }
    mx = warp_max(mx);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = __expf(v[i] - mx); sum += v[i]; }
    sum = warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] /= sum;
    float picked_sum = 0.f;
    float pw[8]; int pid[8];
    for (int k = 0; k < 8; k++) {
        // best local candidate
        float bv = -1.f; int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        pw[k] = bv; pid[k] = bi; picked_sum += bv;
        if (bi / 8 == lane) v[bi % 8] = -2.f;
    }
    // Slot order: slots 0-3 go to GPU 0, 4-7 to GPU 1 (two GPUs). Experts are placed by parity of their
    // id (even -> slots 0-3), so an expert used by several tokens of a step is read by one GPU only; a
    // token with more than 4 even (odd) experts moves its lowest-weight extras to the other side. The
    // placement depends only on the token's own experts, so a token's result does not depend on the batch.
    int side[8], ne = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) { side[k] = pid[k] & 1; ne += side[k] == 0; }
    for (int k = 7; k >= 0 && ne > 4; k--) if (side[k] == 0) { side[k] = 1; ne--; }
    for (int k = 7; k >= 0 && ne < 4; k--) if (side[k] == 1) { side[k] = 0; ne++; }
    if (lane < 8) {
        int c0 = 0, c1 = 4, slot = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { int sl = side[k] ? c1++ : c0++; if (k == lane) slot = sl; }
        if (parity) slot = lane;
        float w = 0.f; int id = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == lane) { w = pw[k]; id = pid[k]; }
        ids[t * 8 + slot] = id;
        wts[t * 8 + slot] = w / picked_sum;
    }
}

// Expert up-projection for M tokens x 8 experts: z[t][k][r] = bf16(sum_c W_gu[e][r][c] * u[t][c]), r < R.
// R = 2*I local rows per expert ([gate(I) | up(I)]), packed rows e*R + r. One warp per (t, k, r).
// This GPU computes the experts k in [koff, koff+KL) of each token's top-8; z is [t][kl][R].
__global__ void __launch_bounds__(256) k_moe_up(PW W, const bf16* __restrict__ u,
                                                const int* __restrict__ ids, bf16* __restrict__ z, int M, int R, int KL, int koff) { pdl_enter();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= M * KL * R) return;
    int r = gw % R, tk = gw / R, t = tk / KL;
    size_t row = (size_t)ids[t * 8 + koff + tk % KL] * R + r;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + row * H);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + row * (H / 2));
    const uint4* x4 = reinterpret_cast<const uint4*>(u + (size_t)t * H);
    float acc = 0.f;
    constexpr int U = 4;
    for (int i0 = lane; i0 < H / 8; i0 += 32 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < H / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= H / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], W.base, w);
            uint4 xv = x4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) { float2 b = __bfloat1622float2(xp[j]); acc = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc)); }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) { uint32_t v = W.es[e]; acc = fmaf(x12_escape_value(v), b2f(u[(size_t)t * H + (v >> 16)]), acc); }
    acc = warp_sum(acc);
    if (lane == 0) z[(size_t)tk * R + r] = f2b(acc);
}

// ---- Grouped expert projections for several tokens: each expert's weights are read once for all the
// (token, expert) pairs that use it. Every pair is computed with exactly the arithmetic of k_moe_up /
// k_moe_down (same lane slices, same fma order, same warp sum), so results are bit-identical.
// Groups: g[0] = number of experts used; then for group i: g[1+i] = expert, g[257+i] = first pair,
// g[513+i] = pair count; g[769 ..] = pairs (tk) ordered by group. One block of 256 threads.
constexpr int MOE_G = 769 + 1024;
// Two GPUs, per-token placement: each token's slots 0-3 (group A) go to GPU 0, 4-7 (group B) to GPU 1.
// Swapping a token's two groups leaves its result unchanged (each group's sum keeps its order and the
// two fp32 partials are added commutatively), so a step may choose, per token, which GPU gets which
// group: this picks the swaps (token 0 fixed) minimising the larger count of distinct experts read by a
// GPU, then the total. T <= 8 rows; one block of 128 threads, thread = swap mask.
__global__ void k_balance_groups(int* __restrict__ ids, float* __restrict__ wts, int T) { pdl_enter();
    __shared__ int best[128];
    const int m = threadIdx.x, nm = 1 << (T - 1);
    int cost = 1 << 30;
    if (m < nm) {
        uint32_t a[8] = {}, b[8] = {};
        for (int t = 0; t < T; t++) {
            const bool sw = t > 0 && ((m >> (t - 1)) & 1);
            for (int k = 0; k < 8; k++) {
                const int e = ids[t * 8 + k];
                const bool g0 = (k < 4) != sw;  // computed by GPU 0
#pragma unroll
                for (int w = 0; w < 8; w++) if ((e >> 5) == w) { if (g0) a[w] |= 1u << (e & 31); else b[w] |= 1u << (e & 31); }
            }
        }
        int c0 = 0, c1 = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) { c0 += __popc(a[w]); c1 += __popc(b[w]); }
        cost = (max(c0, c1) << 10) | (c0 + c1);
    }
    best[m] = m < nm ? (cost << 7) | m : 0x7fffffff;  // ties: smallest mask
    __syncthreads();
    for (int o = 64; o; o >>= 1) { if (m < o) best[m] = min(best[m], best[m + o]); __syncthreads(); }
    const int mask = best[0] & 127;
    if (m >= 1 && m < T && ((mask >> (m - 1)) & 1)) {
        for (int k = 0; k < 4; k++) {
            int i = ids[m * 8 + k]; ids[m * 8 + k] = ids[m * 8 + 4 + k]; ids[m * 8 + 4 + k] = i;
            float f = wts[m * 8 + k]; wts[m * 8 + k] = wts[m * 8 + 4 + k]; wts[m * 8 + 4 + k] = f;
        }
    }
}

// Steps of 9..16 rows: the same swaps chosen in two exhaustive stages, tokens 0-7 first (exactly the choice of
// k_balance_groups for 8 rows), then tokens 8..T-1 with the first eight fixed. Any choice of swaps gives the
// same bits (see above); only the number of expert reads changes. One block of 256 threads.
__global__ void k_balance_groups16(int* __restrict__ ids, float* __restrict__ wts, int T) { pdl_enter();
    __shared__ int best[256];
    const int m = threadIdx.x;
    auto eval = [&](int mask, int t0, int t1, int tfix, uint32_t* a, uint32_t* b) {  // tokens t0..t1-1; bit (t - tfix) of mask swaps token t
        for (int t = t0; t < t1; t++) {
            const bool sw = t >= tfix && ((mask >> (t - tfix)) & 1);
            for (int k = 0; k < 8; k++) {
                const int e = ids[t * 8 + k];
                const bool g0 = (k < 4) != sw;
#pragma unroll
                for (int w = 0; w < 8; w++) if ((e >> 5) == w) { if (g0) a[w] |= 1u << (e & 31); else b[w] |= 1u << (e & 31); }
            }
        }
    };
    auto cost_of = [](const uint32_t* a, const uint32_t* b) {
        int c0 = 0, c1 = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) { c0 += __popc(a[w]); c1 += __popc(b[w]); }
        return (max(c0, c1) << 10) | (c0 + c1);
    };
    // stage 1: tokens 0-7, token 0 fixed, 128 masks
    {
        int v = 0x7fffffff;
        if (m < 128) { uint32_t a[8] = {}, b[8] = {}; eval(m, 0, 8, 1, a, b); v = (cost_of(a, b) << 7) | m; }
        best[m] = v;
    }
    __syncthreads();
    for (int o = 128; o; o >>= 1) { if (m < o) best[m] = min(best[m], best[m + o]); __syncthreads(); }
    const int mask1 = best[0] & 127;
    __syncthreads();
    // stage 2: tokens 8..T-1, 2^(T-8) masks
    {
        const int nm = 1 << (T - 8);
        int v = 0x7fffffff;
        if (m < nm) { uint32_t a[8] = {}, b[8] = {}; eval(mask1, 0, 8, 1, a, b); eval(m, 8, T, 8, a, b); v = (cost_of(a, b) << 8) | m; }
        best[m] = v;
    }
    __syncthreads();
    for (int o = 128; o; o >>= 1) { if (m < o) best[m] = min(best[m], best[m + o]); __syncthreads(); }
    const int mask2 = best[0] & 255;
    const bool sw = m >= 1 && m < T && (m < 8 ? (mask1 >> (m - 1)) & 1 : (mask2 >> (m - 8)) & 1);
    if (sw) {
        for (int k = 0; k < 4; k++) {
            int i = ids[m * 8 + k]; ids[m * 8 + k] = ids[m * 8 + 4 + k]; ids[m * 8 + 4 + k] = i;
            float f = wts[m * 8 + k]; wts[m * 8 + k] = wts[m * 8 + 4 + k]; wts[m * 8 + 4 + k] = f;
        }
    }
}

// par 0/1: only the experts whose id has that parity (this GPU's experts in parity placement).
// par 2/3 (prompt chunks): each expert used by the chunk is given to the GPU with the smaller load so far
// (load = expert read + its tokens, experts in id order, the same on both GPUs); own[e] = its GPU;
// this GPU (par - 2) keeps its own experts.
__global__ void k_moe_group(const int* __restrict__ ids, int M, int KL, int koff, int* __restrict__ g, int par = -1,
                            int* __restrict__ own = nullptr) { pdl_enter();
    __shared__ int cnt[256], start[256], fill[256], ow[256];
    const int tid = threadIdx.x, P = M * KL;
    cnt[tid] = 0; fill[tid] = 0; ow[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) { int e = ids[(p / KL) * 8 + koff + p % KL]; if (par < 0 || par >= 2 || (e & 1) == par) atomicAdd(&cnt[e], 1); }
    __syncthreads();
    if (par >= 2) {
        if (tid == 0) {
            int l0 = 0, l1 = 0;
            for (int e = 0; e < 256; e++) if (cnt[e]) { const int c = 64 + cnt[e]; if (l0 <= l1) { ow[e] = 0; l0 += c; } else { ow[e] = 1; l1 += c; } }
        }
        __syncthreads();
        own[tid] = ow[tid];
        if (ow[tid] != par - 2) cnt[tid] = 0;
        __syncthreads();
    }
    if (tid == 0) {
        int s = 0, n = 0;
        for (int e = 0; e < 256; e++) {
            start[e] = s;
            if (cnt[e]) { g[1 + n] = e; g[257 + n] = s; g[513 + n] = cnt[e]; n++; s += cnt[e]; }
        }
        g[0] = n;
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        int e = ids[(p / KL) * 8 + koff + p % KL];
        if (par >= 0 && par < 2 && (e & 1) != par) continue;
        if (par >= 2 && ow[e] != par - 2) continue;
        g[769 + start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

// One warp per (group, row r); pairs of the group in passes of 8.
template <int IN>  // input length per pair: H (up) or I (down)
__device__ __forceinline__ void moe_group_rows(const PW& W, size_t row, const bf16* __restrict__ x, int ldx,
                                               const int* __restrict__ pairs, int np, int lane, float* out_acc, int pass_n) {
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + row * IN);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + row * (IN / 2));
    float acc[8];
#pragma unroll
    for (int q = 0; q < 8; q++) acc[q] = 0.f;
    for (int i = lane; i < IN / 8; i += 32) {
        float w[8];
        x12_unpack8(__ldg(s2 + i), __ldg(n4 + i), W.base, w);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= pass_n) break;
            uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)pairs[q] * ldx)[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) { float2 b = __bfloat1622float2(xp[j]); acc[q] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[q])); }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int q = 0; q < 8; q++) { if (q >= pass_n) break; acc[q] = fmaf(wv, b2f(x[(size_t)pairs[q] * ldx + c]), acc[q]); }
    }
#pragma unroll
    for (int q = 0; q < 8; q++) out_acc[q] = warp_sum(acc[q]);
}

// up: x = u rows by token (pair tk -> token tk / KL), z[tk][R]
__global__ void __launch_bounds__(256) k_moe_up_g(PW W, const bf16* __restrict__ u, const int* __restrict__ g,
                                                  bf16* __restrict__ z, int R, int KL) { pdl_enter();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int grp = gw / R, r = gw % R;
    if (grp >= g[0]) return;
    const int e = g[1 + grp], p0 = g[257 + grp], np = g[513 + grp];
    const size_t row = (size_t)e * R + r;
    for (int b = 0; b < np; b += 8) {
        int tok[8], tk[8], n = min(8, np - b);
        for (int q = 0; q < 8; q++) { tk[q] = q < n ? g[769 + p0 + b + q] : 0; tok[q] = tk[q] / KL; }
        float a[8];
        moe_group_rows<H>(W, row, u, H, tok, np, lane, a, n);
        if (lane == 0) for (int q = 0; q < n; q++) z[(size_t)tk[q] * R + r] = f2b(a[q]);
    }
}
// down: x = act rows by pair, y[tk][H] fp32
__global__ void __launch_bounds__(256) k_moe_down_g(PW W, const bf16* __restrict__ act, const int* __restrict__ g,
                                                    float* __restrict__ y, int I) { pdl_enter();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int grp = gw / H, n = gw % H;
    if (grp >= g[0]) return;
    const int e = g[1 + grp], p0 = g[257 + grp], np = g[513 + grp];
    const size_t row = (size_t)e * H + n;
    for (int b = 0; b < np; b += 8) {
        int tk[8], c = min(8, np - b);
        for (int q = 0; q < 8; q++) tk[q] = q < c ? g[769 + p0 + b + q] : 0;
        float a[8];
        if (I == 512) moe_group_rows<512>(W, row, act, 512, tk, np, lane, a, c);
        else moe_group_rows<256>(W, row, act, 256, tk, np, lane, a, c);
        if (lane == 0) for (int q = 0; q < c; q++) y[(size_t)tk[q] * H + n] = a[q];
    }
}

// act[i] = bf16(silu(g_i) * v_i) where z = [g(512) | v(512)] per row; rows = count of (t,k) pairs.
__global__ void k_silu_mul(const bf16* __restrict__ z, bf16* __restrict__ act, int inter, int ldz = 0) { pdl_enter();
    int row = blockIdx.x;
    if (ldz == 0) ldz = 2 * inter;
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        float g = b2f(z[(size_t)row * ldz + i]), v = b2f(z[(size_t)row * ldz + inter + i]);
        act[(size_t)row * inter + i] = f2b(siluf_(g) * v);
    }
}

// Expert down-projection: y[t][k][n] = sum_i W_d[e][n][i] * act[t][k][i] (fp32), n < 2048, i < I (local).
// Packed rows e*H + n of length I.
__global__ void __launch_bounds__(256) k_moe_down(PW W, const bf16* __restrict__ act,
                                                  const int* __restrict__ ids, float* __restrict__ y, int M, int I, int KL, int koff) { pdl_enter();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= M * KL * H) return;
    int n = gw % H, tk = gw / H, t = tk / KL;
    size_t row = (size_t)ids[t * 8 + koff + tk % KL] * H + n;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + row * I);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + row * (I / 2));
    const uint4* x4 = reinterpret_cast<const uint4*>(act + (size_t)tk * I);
    float acc = 0.f;
    constexpr int U = 4;
    for (int i0 = lane; i0 < I / 8; i0 += 32 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < I / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= I / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], W.base, w);
            uint4 xv = x4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) { float2 b = __bfloat1622float2(xp[j]); acc = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc)); }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) { uint32_t v = W.es[e]; acc = fmaf(x12_escape_value(v), b2f(act[(size_t)tk * I + (v >> 16)]), acc); }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t)tk * H + n] = acc;
}

// Partial routed sum over this GPU's experts: part[t][n] = sum_{kl} w[t][koff+kl] * bf16(y[t][kl][n]) in fp32
// (each expert output rounded to bf16 first, as a bf16 GEMM output would be; spec hc §2.2). The
// partials of the GPUs are summed by the exchange and rounded once (k_moe_final).
__global__ void k_moe_partial(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ part, int KL, int koff, int ldp,
                              const int* __restrict__ ids = nullptr, int par = -1, const int* __restrict__ own = nullptr) { pdl_enter();
    int t = blockIdx.x;
    for (int n = threadIdx.x; n < H; n += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < KL; k++) {
            if (par >= 0 && par < 2 && (ids[t * 8 + koff + k] & 1) != par) continue;
            if (par >= 2 && own[ids[t * 8 + koff + k]] != par - 2) continue;
            acc += w[t * 8 + koff + k] * rb(y[((size_t)t * KL + k) * H + n]);
        }
        part[(size_t)t * ldp + n] = acc;
    }
}
// routed = bf16(sum of partials), shared = bf16(sum of shared-expert partials); buffer [t][2][H].
__global__ void k_moe_final(const float* __restrict__ ex, bf16* __restrict__ routed, bf16* __restrict__ shared) { pdl_enter();
    int t = blockIdx.x;
    for (int n = threadIdx.x; n < H; n += blockDim.x) {
        routed[(size_t)t * H + n] = f2b(ex[(size_t)t * 2 * H + n]);
        shared[(size_t)t * H + n] = f2b(ex[(size_t)t * 2 * H + H + n]);
    }
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet (spec gdn). Projections are done by gemv; these kernels do conv, gating, recurrence
// and the gated norm. Layout per token: qkv[8192] = q(16x128) | k(16x128) | v(32x128).
// ---------------------------------------------------------------------------------------------
// Local layout per token (this GPU's heads): q(KH x 128) | k(KH x 128) | v(VH x 128), C = 4*KH*128 channels.

// Causal depthwise conv (kernel 4) over T new tokens with a 3-row bf16 history per channel.
// out = bf16(silu(sum_k w[c][k] * x[t-3+k])), tap k = 3 is the current token. Updates the history.
// conv_state: [3][C] bf16, oldest first.
// grid (ceil(C/256), BMAX): blockIdx.y = segment (one sequence, its own state slot).
__global__ void k_gdn_conv(const bf16* __restrict__ qkv, bf16* __restrict__ conv_state, const bf16* __restrict__ w,
                           bf16* __restrict__ out, int GDN_CH, bf16* __restrict__ snap, int ldin, const int* __restrict__ seg) { pdl_enter();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    if (c >= GDN_CH || T == 0) return;
    conv_state += (size_t)sl * 3 * GDN_CH;
    if (snap) snap += (size_t)sl * SNAPS * 3 * GDN_CH;
    const int src = seg[3 * BMAX + b];  // >= 0: state left in snapshot src by a rollback
    const bf16* cs = (snap && src >= 0) ? snap + (size_t)src * 3 * GDN_CH : conv_state;
    qkv += (size_t)r0 * ldin; out += (size_t)r0 * GDN_CH;
    float hist[3];
#pragma unroll
    for (int i = 0; i < 3; i++) hist[i] = b2f(cs[i * GDN_CH + c]);
    float w0 = b2f(w[c * 4 + 0]), w1 = b2f(w[c * 4 + 1]), w2 = b2f(w[c * 4 + 2]), w3 = b2f(w[c * 4 + 3]);
    for (int t = 0; t < T; t++) {
        float x = b2f(qkv[(size_t)t * ldin + c]);
        // each bf16 x bf16 product is rounded to bf16 (Triton), then accumulated in fp32
        float acc = rb(w0 * hist[0]);
        acc += rb(w1 * hist[1]);
        acc += rb(w2 * hist[2]);
        acc += rb(w3 * x);
        out[(size_t)t * GDN_CH + c] = f2b(siluf_(acc));
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = x;
        if (snap && t < T - 1)  // history after token t, for rollback after speculative verification
            for (int i = 0; i < 3; i++) snap[((size_t)t * 3 + i) * GDN_CH + c] = f2b(hist[i]);
    }
#pragma unroll
    for (int i = 0; i < 3; i++) conv_state[i * GDN_CH + c] = f2b(hist[i]);
}

// Recurrence. grid (VH, 4), 32 threads: block (h, g) owns value rows v = g*32 + lane of head h, thread v
// keeps its state row S[h][v][0..127] (fp32) in registers. The state is stored transposed,
// state[h][i][v], so that loads and stores are coalesced across the warp.
// Value head h uses key head h/2. Per token:
//   q, k = l2norm (x / sqrt(sum x^2 + 1e-6)), q *= 128^-0.5
//   g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
//   S *= exp(g); u = S k; S += k (beta (v - u)); o = S q
// The norms are summed in the same order as a 128-thread block_sum (bit-identical to that form).
__global__ void __launch_bounds__(32) k_gdn_recurrent(const bf16* __restrict__ xc, const bf16* __restrict__ a_in,
                                                      const bf16* __restrict__ b_in, const float* __restrict__ A_log,
                                                      const float* __restrict__ dt_bias, float* __restrict__ state,
                                                      bf16* __restrict__ o, int KH, float* __restrict__ snap, int ldab,
                                                      const int* __restrict__ seg) { pdl_enter();
    // grid (VH, 4, BMAX): blockIdx.z = segment (one sequence, its own state slot)
    const int h = blockIdx.x, lane = threadIdx.x, v = blockIdx.y * 32 + lane, kh = h / 2, VH = gridDim.x, GDN_CH = 4 * KH * 128;
    const int b = blockIdx.z, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    if (T == 0) return;
    state += (size_t)sl * VH * 128 * 128;
    if (snap) snap += (size_t)sl * SNAPS * VH * 128 * 128;
    const int src = seg[3 * BMAX + b];
    const float* s0 = (snap && src >= 0) ? snap + (size_t)src * VH * 128 * 128 : state;
    xc += (size_t)r0 * GDN_CH; a_in += (size_t)r0 * ldab; b_in += (size_t)r0 * ldab; o += (size_t)r0 * VH * 128;
    __shared__ float qs[128], ks[128];
    float S[128];
    float* st = state + (size_t)h * 128 * 128 + v;  // element i at st[i * 128]
    const float* st0 = s0 + (size_t)h * 128 * 128 + v;
#pragma unroll
    for (int i = 0; i < 128; i++) S[i] = st0[i * 128];
    const float ea = __expf(A_log[h]);
    for (int t = 0; t < T; t++) {
        const bf16* row = xc + (size_t)t * GDN_CH;
        float qv[4], kv[4], sq[4], sk[4];
#pragma unroll
        for (int g = 0; g < 4; g++) {
            qv[g] = b2f(row[kh * 128 + g * 32 + lane]); kv[g] = b2f(row[KH * 128 + kh * 128 + g * 32 + lane]);
            sq[g] = warp_sum(qv[g] * qv[g]); sk[g] = warp_sum(kv[g] * kv[g]);
        }
        float qn = (sq[0] + sq[2]) + (sq[1] + sq[3]), kn = (sk[0] + sk[2]) + (sk[1] + sk[3]);
#pragma unroll
        for (int g = 0; g < 4; g++) { qs[g * 32 + lane] = qv[g] * rsqrtf(qn + 1e-6f) * 0.08838834764831845f; ks[g * 32 + lane] = kv[g] * rsqrtf(kn + 1e-6f); }
        __syncwarp();
        float vv = b2f(row[2 * KH * 128 + h * 128 + v]);
        float ain = b2f(a_in[(size_t)t * ldab + h]) + dt_bias[h];
        float sp = ain > 20.f ? ain : log1pf(__expf(ain));
        float alpha = __expf(-ea * sp);
        float beta = sigmoidf_(b2f(b_in[(size_t)t * ldab + h]));
        float u = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) { S[i] *= alpha; u = fmaf(S[i], ks[i], u); }
        float delta = beta * (vv - u);
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) { S[i] = fmaf(delta, ks[i], S[i]); out = fmaf(S[i], qs[i], out); }
        o[((size_t)t * VH + h) * 128 + v] = f2b(out);
        if (snap && t < T - 1) {  // state after token t, for rollback (same transposed layout)
            float* sp2 = snap + (size_t)t * VH * 128 * 128 + (size_t)h * 128 * 128 + v;
#pragma unroll
            for (int i = 0; i < 128; i++) sp2[i * 128] = S[i];
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 128; i++) st[i * 128] = S[i];
}

// ---- Prompt chunks (no snapshots): the same arithmetic as k_gdn_conv / k_gdn_recurrent, scheduled differently.
// Conv: each thread computes GDN_CT consecutive tokens of one channel; the tiles run in parallel (each output only
// reads its 3 previous inputs). The block row with t0 = 0 reads the old history and writes the new one.
// grid (ceil(C/256), ceil(Tmax/GDN_CT), BMAX).
constexpr int GDN_CT = 16;
__global__ void k_gdn_conv_tiled(const bf16* __restrict__ qkv, bf16* __restrict__ conv_state, const bf16* __restrict__ w,
                                 bf16* __restrict__ out, int GDN_CH, int ldin, const int* __restrict__ seg) { pdl_enter();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    const int t0 = blockIdx.y * GDN_CT;
    if (c >= GDN_CH || t0 >= T) return;
    conv_state += (size_t)sl * 3 * GDN_CH;
    qkv += (size_t)r0 * ldin; out += (size_t)r0 * GDN_CH;
    float hist[3];
#pragma unroll
    for (int i = 0; i < 3; i++) { const int j = t0 - 3 + i; hist[i] = j >= 0 ? b2f(qkv[(size_t)j * ldin + c]) : b2f(conv_state[(j + 3) * GDN_CH + c]); }
    const float w0 = b2f(w[c * 4 + 0]), w1 = b2f(w[c * 4 + 1]), w2 = b2f(w[c * 4 + 2]), w3 = b2f(w[c * 4 + 3]);
    const int t1 = min(t0 + GDN_CT, T);
    for (int t = t0; t < t1; t++) {
        float x = b2f(qkv[(size_t)t * ldin + c]);
        float acc = rb(w0 * hist[0]);
        acc += rb(w1 * hist[1]);
        acc += rb(w2 * hist[2]);
        acc += rb(w3 * x);
        out[(size_t)t * GDN_CH + c] = f2b(siluf_(acc));
        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = x;
    }
    if (t0 == 0) {  // history after the T tokens: inputs T-3 .. T-1 (older entries of the old history if T < 3)
        bf16 nh[3];
#pragma unroll
        for (int i = 0; i < 3; i++) { const int j = T - 3 + i; nh[i] = j >= 0 ? qkv[(size_t)j * ldin + c] : conv_state[(j + 3) * GDN_CH + c]; }
#pragma unroll
        for (int i = 0; i < 3; i++) conv_state[i * GDN_CH + c] = nh[i];
    }
}
// Per-row inputs of the recurrence, as k_gdn_recurrent computes them: normalised q (times 128^-0.5) and k of each
// key head, alpha = exp(g) and beta of each value head. qk: [T][2][KH][128] fp32, ab: [T][VH][2] fp32.
// grid (T, KH), 32 threads.
__global__ void __launch_bounds__(32) k_gdn_prep(const bf16* __restrict__ xc, const bf16* __restrict__ a_in, const bf16* __restrict__ b_in,
                                                 const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                 float* __restrict__ qk, float* __restrict__ ab, int ldab) { pdl_enter();
    const int t = blockIdx.x, kh = blockIdx.y, KH = gridDim.y, lane = threadIdx.x, GDN_CH = 4 * KH * 128;
    const bf16* row = xc + (size_t)t * GDN_CH;
    float qv[4], kv[4], sq[4], sk[4];
#pragma unroll
    for (int g = 0; g < 4; g++) {
        qv[g] = b2f(row[kh * 128 + g * 32 + lane]); kv[g] = b2f(row[KH * 128 + kh * 128 + g * 32 + lane]);
        sq[g] = warp_sum(qv[g] * qv[g]); sk[g] = warp_sum(kv[g] * kv[g]);
    }
    float qn = (sq[0] + sq[2]) + (sq[1] + sq[3]), kn = (sk[0] + sk[2]) + (sk[1] + sk[3]);
    float* qo = qk + ((size_t)t * 2 * KH + kh) * 128;
    float* ko = qk + ((size_t)t * 2 * KH + KH + kh) * 128;
#pragma unroll
    for (int g = 0; g < 4; g++) { qo[g * 32 + lane] = qv[g] * rsqrtf(qn + 1e-6f) * 0.08838834764831845f; ko[g * 32 + lane] = kv[g] * rsqrtf(kn + 1e-6f); }
    if (lane < 2) {
        const int h = 2 * kh + lane, VH = 2 * KH;
        const float ea = __expf(A_log[h]);
        float ain = b2f(a_in[(size_t)t * ldab + h]) + dt_bias[h];
        float sp = ain > 20.f ? ain : log1pf(__expf(ain));
        float alpha = __expf(-ea * sp);
        float beta = sigmoidf_(b2f(b_in[(size_t)t * ldab + h]));
        ab[((size_t)t * VH + h) * 2] = alpha; ab[((size_t)t * VH + h) * 2 + 1] = beta;
    }
}
// Recurrence over prepared rows. Same per-element operations as k_gdn_recurrent, in the same order; the loop of
// token t (S += k delta, o = S q) and the first loop of token t+1 (S *= alpha, u = S k) are run as one loop over i
// (two independent fma chains). The inputs of token t+3 are copied to shared memory (cp.async) while token t runs.
// grid (VH, 4, BMAX), 32 threads.
struct GdnRow { float4 q[32], k[32]; bf16 v[32]; float2 ab; float2 pad; };
__device__ __forceinline__ void gdn_cpa(void* s, const void* g, int bytes) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    if (bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory");
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sa), "l"(g) : "memory");
}
__global__ void __launch_bounds__(32) k_gdn_recurrent_prep(const bf16* __restrict__ xc, const float* __restrict__ qk,
                                                           const float* __restrict__ ab, float* __restrict__ state,
                                                           bf16* __restrict__ o, int KH, const int* __restrict__ seg) { pdl_enter();
    const int h = blockIdx.x, lane = threadIdx.x, v = blockIdx.y * 32 + lane, kh = h / 2, VH = gridDim.x, GDN_CH = 4 * KH * 128;
    const int b = blockIdx.z, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    if (T == 0) return;
    state += (size_t)sl * VH * 128 * 128;
    xc += (size_t)r0 * GDN_CH; qk += (size_t)r0 * 2 * KH * 128; ab += (size_t)r0 * VH * 2; o += (size_t)r0 * VH * 128;
    __shared__ GdnRow rb4[4];  // token t in rb4[t % 4]
    auto fetch = [&](int t) {  // copies of token t (if any), one commit group per call
        if (t < T) {
            GdnRow& r = rb4[t & 3];
            gdn_cpa(&r.q[lane], qk + ((size_t)t * 2 * KH + kh) * 128 + 4 * lane, 16);
            gdn_cpa(&r.k[lane], qk + ((size_t)t * 2 * KH + KH + kh) * 128 + 4 * lane, 16);
            if (lane < 4) gdn_cpa(&r.v[8 * lane], xc + (size_t)t * GDN_CH + 2 * KH * 128 + h * 128 + blockIdx.y * 32 + 8 * lane, 16);
            else if (lane == 4) gdn_cpa(&r.ab, ab + ((size_t)t * VH + h) * 2, 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float S[128];
    float* st = state + (size_t)h * 128 * 128 + v;
    fetch(0); fetch(1); fetch(2);
#pragma unroll
    for (int i = 0; i < 128; i++) S[i] = st[i * 128];
    asm volatile("cp.async.wait_group 1;" ::: "memory");  // tokens 0 and 1
    __syncwarp();
    float u = 0.f;
    {
        const float a0 = rb4[0].ab.x;
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 kk = rb4[0].k[i4];
            S[4 * i4 + 0] *= a0; u = fmaf(S[4 * i4 + 0], kk.x, u);
            S[4 * i4 + 1] *= a0; u = fmaf(S[4 * i4 + 1], kk.y, u);
            S[4 * i4 + 2] *= a0; u = fmaf(S[4 * i4 + 2], kk.z, u);
            S[4 * i4 + 3] *= a0; u = fmaf(S[4 * i4 + 3], kk.w, u);
        }
    }
    for (int t = 0; t < T; t++) {
        fetch(t + 3);  // into the buffer of token t - 1, done by every lane (last __syncwarp)
        const GdnRow& c = rb4[t & 3];
        const GdnRow& n = rb4[(t + 1) & 3];
        const float delta = c.ab.y * (b2f(c.v[lane]) - u);
        float out = 0.f, un = 0.f;
        if (t + 1 < T) {
            const float an = n.ab.x;
#pragma unroll
            for (int i4 = 0; i4 < 32; i4++) {
                const float4 kk = c.k[i4], qq = c.q[i4], kn = n.k[i4];
                S[4 * i4 + 0] = fmaf(delta, kk.x, S[4 * i4 + 0]); out = fmaf(S[4 * i4 + 0], qq.x, out); S[4 * i4 + 0] *= an; un = fmaf(S[4 * i4 + 0], kn.x, un);
                S[4 * i4 + 1] = fmaf(delta, kk.y, S[4 * i4 + 1]); out = fmaf(S[4 * i4 + 1], qq.y, out); S[4 * i4 + 1] *= an; un = fmaf(S[4 * i4 + 1], kn.y, un);
                S[4 * i4 + 2] = fmaf(delta, kk.z, S[4 * i4 + 2]); out = fmaf(S[4 * i4 + 2], qq.z, out); S[4 * i4 + 2] *= an; un = fmaf(S[4 * i4 + 2], kn.z, un);
                S[4 * i4 + 3] = fmaf(delta, kk.w, S[4 * i4 + 3]); out = fmaf(S[4 * i4 + 3], qq.w, out); S[4 * i4 + 3] *= an; un = fmaf(S[4 * i4 + 3], kn.w, un);
            }
        } else {
#pragma unroll
            for (int i4 = 0; i4 < 32; i4++) {
                const float4 kk = c.k[i4], qq = c.q[i4];
                S[4 * i4 + 0] = fmaf(delta, kk.x, S[4 * i4 + 0]); out = fmaf(S[4 * i4 + 0], qq.x, out);
                S[4 * i4 + 1] = fmaf(delta, kk.y, S[4 * i4 + 1]); out = fmaf(S[4 * i4 + 1], qq.y, out);
                S[4 * i4 + 2] = fmaf(delta, kk.z, S[4 * i4 + 2]); out = fmaf(S[4 * i4 + 2], qq.z, out);
                S[4 * i4 + 3] = fmaf(delta, kk.w, S[4 * i4 + 3]); out = fmaf(S[4 * i4 + 3], qq.w, out);
            }
        }
        o[((size_t)t * VH + h) * 128 + v] = f2b(out);
        u = un;
        asm volatile("cp.async.wait_group 1;" ::: "memory");  // token t + 2 is in (t + 3 may still be in flight)
        __syncwarp();          // and every lane is done with token t's buffer
    }
#pragma unroll
    for (int i = 0; i < 128; i++) st[i * 128] = S[i];
}

// Gated RMSNorm per value head (group 128): y = bf16( rmsnorm(o) * w * sigmoid(z) ) (output_gate_type sigmoid),
// weight used as w (not 1+w).
// grid (VH, T), 128 threads.
__global__ void k_gdn_norm_gate(const bf16* __restrict__ o, const bf16* __restrict__ z, const bf16* __restrict__ w,
                                bf16* __restrict__ y, float eps, int ldz) { pdl_enter();
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    __shared__ float sh[32];
    size_t off = ((size_t)t * gridDim.x + h) * 128 + i;
    float x = b2f(o[off]);
    float ss = block_sum(x * x, sh);
    float r = rsqrtf(ss / 128.f + eps);
    float zz = b2f(z[(size_t)t * ldz + h * 128 + i]);
    y[off] = f2b(x * r * b2f(w[i]) * sigmoidf_(zz));
}

// ---------------------------------------------------------------------------------------------
// PLE gate (spec ple §5): one block per (stream s, token t), 256 threads.
// ---------------------------------------------------------------------------------------------
__global__ void k_ple_gate(const bf16* __restrict__ key, const bf16* __restrict__ val, const bf16* __restrict__ X,
                           const bf16* __restrict__ nk, const bf16* __restrict__ nq, const bf16* __restrict__ ncw,
                           bf16* __restrict__ gated, bf16* __restrict__ cin, float eps) { pdl_enter();
    int s = blockIdx.x, t = blockIdx.y;
    __shared__ float sh[32];
    const size_t base = (size_t)t * HH + s * H;
    float sk = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float k = b2f(key[base + i]), q = b2f(X[base + i]);
        sk += k * k; sq += q * q;
    }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    float rk = rsqrtf(sk / H + eps), rq = rsqrtf(sq / H + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float kn = rb(b2f(key[base + i]) * rk * (1.f + b2f(nk[s * H + i])));
        float qn = rb(b2f(X[base + i]) * rq * (1.f + b2f(nq[s * H + i])));
        dot += rb(kn * qn);
    }
    dot = rb(block_sum(dot, sh));
    float d = rb(dot / sqrtf(2048.f));
    float sgn = d < 0 ? -1.f : (d > 0 ? 1.f : 0.f);
    float mag = rb(sqrtf(fmaxf(fabsf(d), 1e-6f)));
    float g = rb(sigmoidf_(sgn * mag));
    float sg = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float gv = rb(g * b2f(val[(size_t)t * H + i]));
        gated[base + i] = f2b(gv);
        sg += gv * gv;
    }
    sg = block_sum(sg, sh);
    float rg = rsqrtf(sg / H + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float gv = b2f(gated[base + i]);
        cin[base + i] = f2b(gv * rg * (1.f + b2f(ncw[s * H + i])));
    }
}

// PLE dilated conv + residuals (spec ple §6): hist [9][8192] bf16 = last 9 committed cin rows (oldest first).
// out[t][c] = bf16(X + bf16(gated + bf16(silu(bf16(sum_k w[c][k] * window[t+3k]))))), window = hist ++ cin.
// The history is updated with all T rows (prefill/decode; speculative commit is handled by the host).
// grid (HH/256, BMAX): blockIdx.y = segment (one sequence, its own history slot).
__global__ void k_ple_conv(const bf16* __restrict__ cin, const bf16* __restrict__ gated, const bf16* __restrict__ X,
                           const bf16* __restrict__ w, bf16* __restrict__ hist, bf16* __restrict__ out,
                           bf16* __restrict__ snap, const int* __restrict__ seg) { pdl_enter();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    if (c >= HH || T == 0) return;
    hist += (size_t)sl * 9 * HH;
    if (snap) snap += (size_t)sl * SNAPS * 9 * HH;
    const int src = seg[3 * BMAX + b];
    const bf16* h0 = (snap && src >= 0) ? snap + (size_t)src * 9 * HH : hist;
    const size_t ro = (size_t)r0 * HH;
    cin += ro; gated += ro; X += ro; out += ro;
    float wk[4];
#pragma unroll
    for (int k = 0; k < 4; k++) wk[k] = b2f(w[c * 4 + k]);
    float hv[9];  // read before any snapshot is written (the source may be one of them)
#pragma unroll
    for (int i = 0; i < 9; i++) hv[i] = b2f(h0[i * HH + c]);
    auto win = [&](int j) -> float { return j < 9 ? hv[j] : b2f(cin[(size_t)(j - 9) * HH + c]); };
    for (int t = 0; t < T; t++) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) acc += wk[k] * win(t + 3 * k);
        float cv = rb(acc);
        float y = rb(cv * sigmoidf_(cv));
        float tmp = rb(b2f(gated[(size_t)t * HH + c]) + y);
        out[(size_t)t * HH + c] = f2b(b2f(X[(size_t)t * HH + c]) + tmp);
        if (snap && t < T - 1)  // history after token t = window rows t+1 .. t+9
            for (int i = 0; i < 9; i++) snap[((size_t)t * 9 + i) * HH + c] = f2b(win(t + 1 + i));
    }
    // new history = last 9 rows of (hist ++ cin[0:T])
    float nh[9];
#pragma unroll
    for (int i = 0; i < 9; i++) nh[i] = win(T + i);
#pragma unroll
    for (int i = 0; i < 9; i++) hist[i * HH + c] = f2b(nh[i]);
}

// ---------------------------------------------------------------------------------------------
// MTP head helpers
// ---------------------------------------------------------------------------------------------
// e[t] = embedding row of ids[t] (single stream).
__global__ void k_embed_row(const bf16* __restrict__ table, const int* __restrict__ ids, bf16* __restrict__ e) { pdl_enter();
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) e[(size_t)t * H + i] = table[(size_t)ids[t] * H + i];
}
// GemmaRMSNorm over n elements per row: y = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)). grid T.
__global__ void k_gemma_norm(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y, int n, float eps) { pdl_enter();
    int t = blockIdx.x;
    __shared__ float sh[32];
    const bf16* r = x + (size_t)t * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = b2f(r[i]); ss += v * v; }
    ss = block_sum(ss, sh);
    float k = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = b2f(r[i]) * k; y[(size_t)t * n + i] = f2b(fmaf(v, b2f(w[i]), v)); }
}
// S[t][s][i] = bf16(F[t][s][i] + E[t][i]) in place (F was written into S). grid T.
__global__ void k_add_streams(bf16* __restrict__ S, const bf16* __restrict__ E) { pdl_enter();
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float e = b2f(E[(size_t)t * H + i]);
#pragma unroll
        for (int s = 0; s < HC; s++) { size_t o = (size_t)t * HH + s * H + i; S[o] = f2b(b2f(S[o]) + e); }
    }
}

// ---------------------------------------------------------------------------------------------
// Draft-only LM head in 4 bits (symmetric, one bf16 scale per 32 columns). It only proposes draft
// tokens; every emitted token is still chosen by the exact BF16 head of the target.
// q: [rows][K/2] offset-binary nibbles (w = (n - 8) * scale), sc: [rows][K/32]. One warp per row, M = 1.
// ---------------------------------------------------------------------------------------------
struct Q4W { const uint8_t* q; const bf16* sc; int rows, K; };
// grid (rows*32/256, BMAX): logits of the last row of each segment b -> y[b][rows]; x rows of H elements.
__global__ void __launch_bounds__(256) k_gemv_q4(Q4W W, const bf16* __restrict__ x, float* __restrict__ y, const int* __restrict__ seg) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y, n = seg[3 * b + 1];
    if (row >= W.rows || n == 0) return;
    x += (size_t)(seg[3 * b] + n - 1) * H; y += (size_t)b * W.rows;
    const int K = W.K;
    const uint4* q4 = reinterpret_cast<const uint4*>(W.q + (size_t)row * (K / 2));
    const bf16* sc = W.sc + (size_t)row * (K / 32);
    float acc = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        uint4 qv = __ldg(q4 + g);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint4* x4 = reinterpret_cast<const uint4*>(x + g * 32);
        float part = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            uint4 xv = x4[c];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                int n0 = (qw[c] >> (8 * j)) & 0xF, n1 = (qw[c] >> (8 * j + 4)) & 0xF;
                part = fmaf((float)(n0 - 8), b.x, fmaf((float)(n1 - 8), b.y, part));
            }
        }
        acc = fmaf(part, b2f(sc[g]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 4-bit logits of rows 0..M-1 (MTP draft head, and pre-pass of the lazy LM head below): y[m][row].
template <int M>
__global__ void __launch_bounds__(256) k_q4_rows(Q4W W, const bf16* __restrict__ x, float* __restrict__ y, int ldy) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    const int K = W.K;
    const uint4* q4 = reinterpret_cast<const uint4*>(W.q + (size_t)row * (K / 2));
    const bf16* sc = W.sc + (size_t)row * (K / 32);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        uint4 qv = __ldg(q4 + g);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const float s = b2f(sc[g]);
#pragma unroll
        for (int m = 0; m < M; m++) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * H + g * 32);
            float part = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 xv = x4[c];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 b = __bfloat1622float2(xp[j]);
                    int n0 = (qw[c] >> (8 * j)) & 0xF, n1 = (qw[c] >> (8 * j + 4)) & 0xF;
                    part = fmaf((float)(n0 - 8), b.x, fmaf((float)(n1 - 8), b.y, part));
                }
            }
            acc[m] = fmaf(part, s, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) { float v = warp_sum(acc[m]); if (lane == 0) y[(size_t)m * ldy + row] = v; }
}
// k_q4_rows over a subset of rows (QE_MTP_HOT): row r of W is output row map[r]. Same arithmetic per row.
template <int M>
__global__ void __launch_bounds__(256) k_q4_rows_map(Q4W W, const bf16* __restrict__ x, float* __restrict__ y, int ldy, const int* __restrict__ map) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    const int K = W.K;
    const uint4* q4 = reinterpret_cast<const uint4*>(W.q + (size_t)row * (K / 2));
    const bf16* sc = W.sc + (size_t)row * (K / 32);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        uint4 qv = __ldg(q4 + g);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const float s = b2f(sc[g]);
#pragma unroll
        for (int m = 0; m < M; m++) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * H + g * 32);
            float part = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 xv = x4[c];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 b = __bfloat1622float2(xp[j]);
                    int n0 = (qw[c] >> (8 * j)) & 0xF, n1 = (qw[c] >> (8 * j + 4)) & 0xF;
                    part = fmaf((float)(n0 - 8), b.x, fmaf((float)(n1 - 8), b.y, part));
                }
            }
            acc[m] = fmaf(part, s, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) { float v = warp_sum(acc[m]); if (lane == 0) y[(size_t)m * ldy + map[row]] = v; }
}
__global__ void k_fill_f(float* y, int n, float v) { pdl_enter(); int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = v; }
__global__ void k_rownorm(const bf16* __restrict__ x, float* __restrict__ out) { pdl_enter();
    __shared__ float sh[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { float v = b2f(x[(size_t)blockIdx.x * H + i]); s += v * v; }
    s = block_sum(s, sh);
    if (threadIdx.x == 0) out[blockIdx.x] = sqrtf(s);
}
// 6-bit copy of the LM head (pre-pass of top-k requests): symmetric per 32 columns, value = scale * (n - 32),
// scale = max|w| / 31. A group of 32 columns is three 64-bit words: word i holds columns 10 i .. 10 i + 9 in its
// low 60 bits; the three top nibbles together hold columns 30 and 31.
struct Q6W { const unsigned long long* q; const bf16* sc; int rows, K; };
template <int M>
__global__ void __launch_bounds__(256) k_q6_rows(Q6W W, const bf16* __restrict__ x, float* __restrict__ y, int ldy) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    const int K = W.K;
    const unsigned long long* q = W.q + (size_t)row * (K / 32) * 3;
    const bf16* sc = W.sc + (size_t)row * (K / 32);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        const unsigned long long w[3] = {__ldg(q + 3 * g), __ldg(q + 3 * g + 1), __ldg(q + 3 * g + 2)};
        const float s = b2f(sc[g]);
        float n[32];
#pragma unroll
        for (int i = 0; i < 3; i++)
#pragma unroll
            for (int j = 0; j < 10; j++) n[10 * i + j] = (float)((int)((w[i] >> (6 * j)) & 63ull) - 32);
        const unsigned e = (unsigned)(w[0] >> 60) | ((unsigned)(w[1] >> 60) << 4) | ((unsigned)(w[2] >> 60) << 8);
        n[30] = (float)((int)(e & 63u) - 32); n[31] = (float)((int)(e >> 6) - 32);
#pragma unroll
        for (int m = 0; m < M; m++) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * H + g * 32);
            float part = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 xv = x4[c];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 b = __bfloat1622float2(xp[j]);
                    part = fmaf(n[8 * c + 2 * j], b.x, fmaf(n[8 * c + 2 * j + 1], b.y, part));
                }
            }
            acc[m] = fmaf(part, s, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) { float v = warp_sum(acc[m]); if (lane == 0) y[(size_t)m * ldy + row] = v; }
}

// ---- Lazy LM head (QE_LAZY_HEAD): exact top-k through a low-precision pre-pass and an anchored threshold.
// Notation for row t (final-norm output x_t) and local vocabulary row r: full[t][r] = the fp32 logit k_pgemv
// computes, approx[t][r] = the fp32 logit of the 4- or 6-bit copy (k_q4_rows / k_q6_rows). Selection compares
// bf16-rounded logits rb(full) (k_argmax_local, k_sample), ties included.
//   1. anchors: per rank and row, m = 2k+2 tokens with large approx (k_head_anchor); their full logits are
//      computed (k_head_exact) and exchanged between the ranks (sum_peer on a buffer where each rank fills
//      its own part and leaves zeros elsewhere);
//   2. threshold thr[t] = k-th largest rb(full) among all the anchors of the row (k_head_thr), the same on
//      every rank. It is the k-th largest of a subset, so thr <= the true k-th largest rb(full) of the row;
//   3. token r survives iff rb(approx + e[r] * |x_t|) >= thr[t] (k_head_survive), where e[r] bounds
//      |full - approx| / |x_t| (see lazy_bound in engine.cu: quantisation residual by Cauchy-Schwarz plus the
//      fp32 rounding of both kernels and of this test). rb is monotone, so every token whose rb(full) reaches
//      the true k-th largest value survives: the top-k set with its ties is inside the survivors;
//   4. survivors get full[t][r] recomputed by k_head_exact, which runs exactly the arithmetic of k_pgemv
//      for a row (same lane partition, same fma chain, escapes, same warp reduction); the others are -inf.
// Argmax (k = 1) and top-k sampling (k = top_k) therefore see the values the full head gives them.
constexpr int HEAD_AM = 128;    // anchors per row and rank (2k+2 <= HEAD_AM: k <= 63)
constexpr int HEAD_ROWS = 32;   // rows per pass (survivor masks are 32 bits)
// Anchors of row t (one block per row): the m best of the per-thread maxima of approx (thread i scans tokens
// i mod 1024), or of the per-warp maxima when m <= 8. Any set of tokens is a valid set of anchors; these are
// (nearly) the m largest. Entries t*m .. t*m+m-1 of the list (token, mask = row t), count = rows * m.
__global__ void __launch_bounds__(1024) k_head_anchor(const float* __restrict__ approx, int ld, int n, int m,
                                                      int* __restrict__ uidx, unsigned* __restrict__ umask, int* __restrict__ ucount) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* a = approx + (size_t)t * ld;
    __shared__ float sv[1024]; __shared__ int si[1024];
    float b = a[tid]; int bi = tid;  // n >= 1024
    for (int r = tid + 1024; r < n; r += 1024) { float v = a[r]; if (v > b) { b = v; bi = r; } }
    int nc = 1024;
    if (m <= 8) {
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > b || (ov == b && oi < bi)) { b = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = b; si[warp] = bi; }
        nc = 32;
    } else { sv[tid] = b; si[tid] = bi; }
    __syncthreads();
    if (tid < nc) {
        const float v = sv[tid]; int rank = 0;
        for (int j = 0; j < nc; j++) { float o = sv[j]; rank += (o > v || (o == v && j < tid)) ? 1 : 0; }
        if (rank < m) { uidx[t * m + rank] = si[tid]; umask[t * m + rank] = 1u << t; }
    }
    if (t == 0 && tid == 0) *ucount = gridDim.x * m;
}
// Full logits of the listed tokens: entry i = vocabulary row uidx[i], for the rows t set in umask[i] (x row t).
// One warp per entry; per row exactly the arithmetic of k_pgemv (lane j takes weights 8 (j + 32 i), fma pairs in
// order, the row's escapes, warp_sum). compact: one row per entry, value to out[i]; else to out[t * ld + row].
__global__ void __launch_bounds__(256) k_head_exact(PW W, const bf16* __restrict__ x, const int* __restrict__ uidx,
                                                    const unsigned* __restrict__ umask, const int* __restrict__ ucount,
                                                    float* __restrict__ out, int ld, bool compact) {
    const int lane = threadIdx.x & 31, nw = gridDim.x * 8;
    const int total = *ucount;
    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < total; i += nw) {
        const int row = uidx[i];
        const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * H);
        const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (H / 2));
        for (unsigned mk = umask[i]; mk; mk &= mk - 1) {
            const int t = __ffs(mk) - 1;
            const bf16* xr = x + (size_t)t * H;
            float acc = 0.f;
            for (int j = lane; j < H / 8; j += 32) {
                float w[8];
                x12_unpack8(__ldg(s2 + j), __ldg(n4 + j), W.base, w);
                uint4 xv = *reinterpret_cast<const uint4*>(xr + j * 8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int q = 0; q < 4; q++) { float2 b = __bfloat1622float2(xp[q]); acc = fmaf(w[2 * q], b.x, fmaf(w[2 * q + 1], b.y, acc)); }
            }
            for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) { uint32_t v = W.es[e]; acc = fmaf(x12_escape_value(v), b2f(xr[v >> 16]), acc); }
            acc = warp_sum(acc);
            if (lane == 0) { if (compact) out[i] = acc; else out[(size_t)t * ld + row] = acc; }
        }
    }
}
// Threshold of row t (one block per row): k-th largest rb(full) among the anchors xa[w][c][m] of every rank
// (ties by position, any order gives the same value). Also resets the survivor counters.
__global__ void __launch_bounds__(256) k_head_thr(const float* __restrict__ xa, int W, int c, int m, int k,
                                                  float* __restrict__ thr, int* __restrict__ nsurv, int* __restrict__ ucount) {
    const int t = blockIdx.x, tid = threadIdx.x, n = W * m;  // n <= 8 * HEAD_AM
    __shared__ float sv[8 * HEAD_AM];
    for (int i = tid; i < n; i += blockDim.x) sv[i] = rb(xa[((size_t)(i / m) * c + t) * m + i % m]);
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = sv[i]; int rank = 0;
        for (int j = 0; j < n; j++) { float o = sv[j]; rank += (o > v || (o == v && j < i)) ? 1 : 0; }
        if (rank == k - 1) thr[t] = v;
    }
    if (tid == 0) { nsurv[t] = 0; if (t == 0) *ucount = 0; }
}
// Survivors of rows 0..c-1 (one thread per vocabulary row r): row t keeps r iff rb(approx + e[r] * |x_t|) >= thr[t],
// else approx[t][r] = -inf (xn[t] * 1.0001 >= |x_t|: k_rownorm is fp32). Tokens kept by at least one row go to the list (token, mask of rows); nsurv[t] counts
// the row's survivors.
__global__ void __launch_bounds__(256) k_head_survive(float* __restrict__ approx, int ld, int n, int c, const float* __restrict__ e,
                                                      const float* __restrict__ xn, const float* __restrict__ thr, float fault,
                                                      int* __restrict__ uidx, unsigned* __restrict__ umask, int* __restrict__ ucount,
                                                      int* __restrict__ nsurv) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    const bool in = r < n;
    const float er = in ? e[r] * fault : 0.f;  // fault = 1 (exact product) except in the QE_LAZY_CHECK self-test
    unsigned mk = 0;
    for (int t = 0; t < c; t++) {
        bool keep = false;
        if (in) {
            float* p = approx + (size_t)t * ld + r;
            keep = rb(fmaf(er, xn[t] * 1.0001f, *p)) >= thr[t];
            if (!keep) *p = -INFINITY;
        }
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        if (lane == 0 && bal) atomicAdd(&nsurv[t], __popc(bal));
        if (keep) mk |= 1u << t;
    }
    const unsigned any = __ballot_sync(0xffffffffu, mk != 0);
    if (any) {
        int base = 0;
        if (lane == 0) base = atomicAdd(ucount, __popc(any));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (mk) { const int q = base + __popc(any & ((1u << lane) - 1)); uidx[q] = r; umask[q] = mk; }
    }
}
// QE_LAZY_CHECK: lazy rows against the full head (rows 0..c-1). bad[0]: kept logits whose bits differ from the
// full head's; bad[1]: dropped tokens whose rb(full) reaches the row's threshold; bad[2], bad[3]: one such (row, token).
__global__ void k_head_check(const float* __restrict__ lazy, const float* __restrict__ full, int ld, int n, int c,
                             const float* __restrict__ thr, int* __restrict__ bad) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    for (int t = 0; t < c; t++) {
        const float v = lazy[(size_t)t * ld + r], w = full[(size_t)t * ld + r];
        if (v == -INFINITY) { if (!(rb(w) < thr[t])) { atomicAdd(&bad[1], 1); bad[2] = t; bad[3] = r; } }
        else if (__float_as_uint(v) != __float_as_uint(w)) { atomicAdd(&bad[0], 1); bad[2] = t; bad[3] = r; }
    }
}

// PLE n-gram rows from the device table: out[t][hl*128 + i] = tab[pid[t][hl]][i]. grid (NHL, T), 128 threads.
__global__ void k_ple_gather(const bf16* __restrict__ tab, const int64_t* __restrict__ pid, bf16* __restrict__ out, int NHL) { pdl_enter();
    int hl = blockIdx.x, t = blockIdx.y;
    out[((size_t)t * NHL + hl) * 128 + threadIdx.x] = tab[pid[t * NHL + hl] * 128 + threadIdx.x];
}
// [W][T][C] (GPU r holds columns r*C ..) -> [T][W*C]. grid T.
__global__ void k_ple_place(const bf16* __restrict__ in, bf16* __restrict__ out, int T, int C) { pdl_enter();
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { int r = i / C, c = i % C; out[(size_t)t * H + i] = in[((size_t)r * T + t) * C + c]; }
}
