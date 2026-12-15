// Core CUDA kernels of the engine. Every kernel documents its rounding points; they follow the
// reference implementation (see engine/spec/*.md) so that the engine reproduces the BF16 model.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using bf16 = __nv_bfloat16;
#include <utility>
#include <vector>
#define pdl_launch(...) pdl_launch_(PDL_LINE_OFS + __LINE__, __VA_ARGS__)
#define PDL_LINE_OFS 100000

// Programmatic dependent launch: a kernel launched with pdl_launch may start while the previous kernel
// of the stream finishes; every kernel first lets its own dependents launch, then waits until its
// predecessor has completed and its writes are visible (griddepcontrol.wait), before touching memory.
// The order of all memory accesses between kernels is therefore unchanged. QE_PDL=0: plain launches.
__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// -DQE_KT (diagnosis build only; the default build has none of this): every kernel records two device
// timestamps, its start (block 0 after griddepcontrol.wait, i.e. after its predecessor completed) and its end
// (thread 0 of the last block to exit), in execution order. The host pairs them with labels noted at capture.
#ifdef QE_KT
constexpr unsigned KT_MAX = 4096;
static __device__ unsigned kt_on, kt_n;
static __device__ unsigned long long kt_ts[2 * KT_MAX], kt_rx[2 * KT_MAX];
__device__ __forceinline__ unsigned long long kt_now() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
struct KtScope {
    __device__ __forceinline__ KtScope() {
        if (kt_on && threadIdx.x == 0 && (blockIdx.x | blockIdx.y | blockIdx.z) == 0) { const unsigned i = kt_n; kt_n = i + 1; if (i < KT_MAX) kt_ts[2 * i] = kt_now(); }
    }
    __device__ __forceinline__ ~KtScope() {
        if (kt_on && threadIdx.x == 0) { const unsigned i = kt_n - 1; if (i < KT_MAX) kt_ts[2 * i + 1] = kt_now(); }
    }
};
__device__ __forceinline__ void kt_rx_mark(int k) { if (kt_on) { const unsigned i = kt_n - 1; if (i < KT_MAX) kt_rx[2 * i + k] = kt_now(); } }
#define pdl_enter() pdl_enter(); KtScope kt_scope_
#define KT_SCOPE() KtScope kt_scope_
#define KT_RX(k) kt_rx_mark(k)
struct KtLab { const char* name; int layer; };
inline std::vector<KtLab>* g_kt_lab = nullptr; inline const char* g_kt_name = "?"; inline int g_kt_layer = -1;
#define KTP(nm) (g_kt_name = (nm))
#define KTLAYER(l) (g_kt_layer = (l))
#define KTL() do { if (g_kt_lab) g_kt_lab->push_back({g_kt_name, g_kt_layer}); } while (0)
#else
#define KT_SCOPE() ((void)0)
#define KT_RX(k) ((void)0)
#define KTP(nm) ((void)0)
#define KTLAYER(l) ((void)0)
#define KTL() ((void)0)
#endif
static bool g_pdl = !getenv("QE_PDL") || atoi(getenv("QE_PDL")) != 0;
// QE_PDL_LINES="a-b,c-d": only the launch sites on those lines (kernels.cuh: line + 100000) use PDL (diagnosis).
static bool pdl_line(int line) {
    static std::vector<std::pair<int, int>> r; static bool init = false;
    if (!init) {
        init = true;
        if (const char* e = getenv("QE_PDL_LINES")) { int a, b, n = 0; while (sscanf(e, "%d-%d%n", &a, &b, &n) == 2) { r.push_back({a, b}); e += n; if (*e == ',') e++; else break; } }
    }
    if (r.empty()) return true;
    for (auto& x : r) if (line >= x.first && line <= x.second) return true;
    return false;
}
template <typename... KArgs, typename... Args>
static void pdl_launch_(int line, void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args&&... args) {
    KTL();
    cudaLaunchConfig_t c = {}; c.gridDim = g; c.blockDim = b; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a; c.numAttrs = g_pdl && pdl_line(line) ? 1 : 0;
    cudaError_t e = cudaLaunchKernelEx(&c, k, std::forward<Args>(args)...);
    if (e != cudaSuccess) { fprintf(stderr, "CUDA %s (pdl_launch)\n", cudaGetErrorString(e)); exit(1); }
}

// Several sequences can share a step. Rows of a step are grouped by sequence: segment b covers rows
// seg[3b] .. seg[3b] + seg[3b+1] - 1 and uses state slot seg[3b+2] (seg[3b+1] = 0: unused segment).
// Per-row slot[t]: the row's state slot. Caches hold MAXLEN positions per slot (cache row = slot*MAXLEN + pos).
constexpr int BMAX = 8;   // segments (sequences) per step
constexpr int SNAPS = 7;  // speculative rows that can be rolled back per sequence (drafts per step <= SNAPS)
__device__ __forceinline__ size_t cache_row(const int* slot, int t, int maxlen, const int* pos) {
    return (size_t)(slot ? slot[t] : 0) * maxlen + pos[t];
}

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // round through bf16
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// Block-wide sum for blockDim.x <= 1024; `sh` needs 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : 0.f;
    return warp_sum(r);
}

// ---------------------------------------------------------------------------------------------
// Lossless 12-bit weight format ("x12"). A bf16 weight is sign(1) | exponent(8) | mantissa(7). In
// this model, 15 consecutive exponent values hold ~99.97 % of every tensor's weights, so each weight
// is stored as one byte sm = sign | mantissa and one nibble n = exponent - base (0..14). The value is
// rebuilt bit for bit. Weights whose exponent falls outside the window (n = 15, decoded as 0 by the
// main loop) are listed per row in `es` (col << 16 | bf16 bits) and added exactly in fp32.
// Reads 1.5 bytes per weight instead of 2.
// ---------------------------------------------------------------------------------------------
struct PW {
    const uint8_t* sm;   // [rows][K]
    const uint8_t* nb;   // [rows][K/2], weight j in nibble j%2 of byte j/2 (low nibble first)
    const int* rp;       // [rows+1] escape range per row
    const uint32_t* es;  // escapes: col << 16 | bf16 bits
    int base, rows, K;
};

__device__ __forceinline__ void x12_unpack8(uint2 s, uint32_t n, int base, float* w) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        uint32_t b = ((j < 4 ? s.x : s.y) >> (8 * (j & 3))) & 0xFFu;
        uint32_t nn = (n >> (4 * j)) & 0xFu;
        uint32_t bits = ((b & 0x80u) << 24) | ((uint32_t)(base + nn) << 23) | ((b & 0x7Fu) << 16);
        w[j] = nn == 15u ? 0.f : __uint_as_float(bits);
    }
}
__device__ __forceinline__ float x12_escape_value(uint32_t e) { return __uint_as_float((e & 0xFFFFu) << 16); }

// Packed variant of k_gemv: same reduction order inside a lane (pairs of products), escapes added
// by the lanes before the warp reduction.
template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_pgemv(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    const int K = W.K;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * K);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (K / 2));
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    constexpr int U = 4;  // loads of U iterations in flight before the (unchanged, in-order) arithmetic
    for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 32 * u; if (i >= K / 8) break;
        float w[8];
        x12_unpack8(sv[u], nv[u], W.base, w);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
            }
        }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
            else y[(size_t)m * ldy + row] = v;
        }
    }
}

template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_pgemv_rowblock(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    int row = blockIdx.x;
    const int K = W.K;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * K);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (K / 2));
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    constexpr int U = 4;  // loads of U iterations in flight before the (unchanged, in-order) arithmetic
    for (int i0 = threadIdx.x; i0 < K / 8; i0 += 256 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 256 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 256 * u; if (i >= K / 8) break;
        float w[8];
        x12_unpack8(sv[u], nv[u], W.base, w);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
            }
        }
        }
    }
    for (int e = W.rp[row] + threadIdx.x; e < W.rp[row + 1]; e += 256) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
    }
    __shared__ float sh[M][8];
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if ((threadIdx.x & 31) == 0) sh[m][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) v += sh[threadIdx.x][w];
        if constexpr (sizeof(OutT) == 2) y[(size_t)threadIdx.x * ldy + row] = f2b(v);
        else y[(size_t)threadIdx.x * ldy + row] = v;
    }
}

// N and K are taken from the packed matrix; the arguments are kept for call-site symmetry and checked.
// More than 8 tokens (prompt chunks): tensor-core GEMM over the packed weights (gemm_x12.cuh, engine.cu).
inline bool g_big_gemm = false;  // set while a prompt chunk runs (decode steps keep the GEMV kernels)
// While a step is captured as graph segments: weight ranges read by the segment being captured (the
// replay prefetches the next segment's weights into L2 while an exchange is in flight).
inline std::vector<std::pair<const void*, size_t>>* g_wrec = nullptr;
inline void wrec(const void* p, size_t n) {
    if (g_wrec && (g_wrec->empty() || g_wrec->back().first != p)) g_wrec->push_back({p, n});
}
template <typename OutT> void x12_gemm_any(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int M, cudaStream_t s);
template <typename OutT>
inline void gemv(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int N, int K, int M, cudaStream_t s) {
    if (N != W.rows || K != W.K) { fprintf(stderr, "gemv: shape %dx%d vs packed %dx%d\n", N, K, W.rows, W.K); exit(1); }
    wrec(W.sm, (size_t)N * K); wrec(W.nb, (size_t)N * K / 2);
    if (M > 8 && g_big_gemm) { x12_gemm_any(W, x, ldx, y, ldy, M, s); return; }
    if (N <= 512 && K >= 1024 && M <= 16) {
        switch (M) {
#define CASE(m) case m: pdl_launch((k_pgemv_rowblock<m, OutT>), N, 256, 0, s, W, x, ldx, y, ldy); return;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
        }
    }
    int blocks = (N * 32 + 255) / 256;
    switch (M) {
#define CASE(m) case m: pdl_launch((k_pgemv<m, OutT>), blocks, 256, 0, s, W, x, ldx, y, ldy); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
        CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
        // rows are independent (same arithmetic per row whatever M): larger steps in chunks of 16
        default: for (int m0 = 0; m0 < M; m0 += 16) gemv(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, N, K, (M - m0) < 16 ? (M - m0) : 16, s);
    }
}

// ---------------------------------------------------------------------------------------------
// GEMV for M tokens: y[m][n] = sum_k W[n][k] * x[m][k]; W bf16 [N][K] row-major (nn.Linear layout),
// x bf16 [M][K] (row stride ldx), fp32 accumulation, one warp per output row, 16-byte loads.
// Output either bf16 (rounded once) or fp32. K must be a multiple of 8.
// ---------------------------------------------------------------------------------------------
template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_gemv(const bf16* __restrict__ W, const bf16* __restrict__ x, int ldx,
                                              OutT* __restrict__ y, int ldy, int N, int K) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int i = lane; i < K / 8; i += 32) {
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 a = __bfloat1622float2(wp[j]), b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
            else y[(size_t)m * ldy + row] = v;
        }
    }
}

// Small-N variant: one 256-thread block per output row (split-K), for N too small to fill the GPU
// with one warp per row.
template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_rowblock(const bf16* __restrict__ W, const bf16* __restrict__ x, int ldx,
                                                       OutT* __restrict__ y, int ldy, int N, int K) { pdl_enter();
    int row = blockIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int i = threadIdx.x; i < K / 8; i += 256) {
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 a = __bfloat1622float2(wp[j]), b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
            }
        }
    }
    __shared__ float sh[M][8];
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if ((threadIdx.x & 31) == 0) sh[m][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) v += sh[threadIdx.x][w];
        if constexpr (sizeof(OutT) == 2) y[(size_t)threadIdx.x * ldy + row] = f2b(v);
        else y[(size_t)threadIdx.x * ldy + row] = v;
    }
}

template <typename OutT>
inline void gemv(const bf16* W, const bf16* x, int ldx, OutT* y, int ldy, int N, int K, int M, cudaStream_t s) {
    wrec(W, (size_t)N * K * 2);
    int blocks = (N * 32 + 255) / 256;
    if (N <= 512 && K >= 1024 && M <= 8) {
        switch (M) {
#define CASE(m) case m: pdl_launch((k_gemv_rowblock<m, OutT>), N, 256, 0, s, W, x, ldx, y, ldy, N, K); return;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    }
    switch (M) {
#define CASE(m) case m: pdl_launch((k_gemv<m, OutT>), blocks, 256, 0, s, W, x, ldx, y, ldy, N, K); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        default: for (int m0 = 0; m0 < M; m0 += 8) gemv(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, N, K, (M - m0) < 8 ? (M - m0) : 8, s);
    }
}

// ---------------------------------------------------------------------------------------------
// Rotary table: cos/sin for rotary_dim 64 (32 frequencies), theta 1e7, stored as bf16 (spec qsa §2.3, A1).
// Row p: [cos_0..cos_31, sin_0..sin_31].
// ---------------------------------------------------------------------------------------------
__global__ void k_rope_table(bf16* table, int max_pos) { pdl_enter();
    int p = blockIdx.x, i = threadIdx.x;  // 32 threads
    if (p >= max_pos || i >= 32) return;
    float inv_freq = powf(10000000.f, -(2.f * i) / 64.f);
    float a = (float)p * inv_freq;
    table[(size_t)p * 64 + i] = f2b(cosf(a));
    table[(size_t)p * 64 + 32 + i] = f2b(sinf(a));
}

// ---------------------------------------------------------------------------------------------
// Per-head Gemma RMSNorm (x * rsqrt(mean x^2 + eps) * (1 + w)) followed by NeoX RoPE on dims 0..63.
// Rounding (spec qsa §2.2): rotated dims -> bf16 after the norm, then -> bf16 after RoPE;
// pass-through dims -> bf16 once. One block of 32*? threads per (token, head); D = head dim.
// src rows: element (t, h, d) at src[t*src_tok + h*src_head + d]; dst likewise.
// ---------------------------------------------------------------------------------------------
template <int D>
__global__ void k_norm_rope(const bf16* __restrict__ src, int src_tok, int src_head, bf16* __restrict__ dst, int dst_tok,
                            int dst_head, const bf16* __restrict__ w, const bf16* __restrict__ rope, const int* __restrict__ pos,
                            float eps, bool dst_by_pos, const int* __restrict__ slot = nullptr, int maxlen = 0) { pdl_enter();
    int t = blockIdx.y, h = blockIdx.x;
    const bf16* x = src + (size_t)t * src_tok + (size_t)h * src_head;
    // dst_by_pos: the destination row is the token's cache row (KV cache writes)
    bf16* y = dst + (dst_by_pos ? cache_row(slot, t, maxlen, pos) : (size_t)t) * dst_tok + (size_t)h * dst_head;
    __shared__ float sh[32];
    __shared__ float rot[64];
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float v = b2f(x[d]); ss += v * v; }
    ss = block_sum(ss, sh);
    float r = rsqrtf(ss / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = b2f(x[d]) * r * (1.f + b2f(w[d]));
        if (d < 64) rot[d] = rb(v);
        else y[d] = f2b(v);
    }
    __syncthreads();
    const bf16* cs = rope + (size_t)pos[t] * 64;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        float c = b2f(cs[i]), s = b2f(cs[32 + i]);
        float a = rot[i], b = rot[i + 32];
        y[i] = f2b(a * c - b * s);
        y[i + 32] = f2b(b * c + a * s);
    }
}

// ---------------------------------------------------------------------------------------------
// Dense causal GQA decode attention with sigmoid output gate (spec qsa §3, valid while the
// sequence is <= 2051 tokens, where QSA is exactly dense).
// q: [T][16 heads][256] (normed, roped). gate: raw gate, element (t,h,d) at gate[t*gate_tok + h*512 + d].
// kv cache: per token [2 kv heads][K(256) | V(256)]  -> 1024 elements per token.
// Token t of the step sits at absolute position pos[t] and attends to cache rows [0, pos[t]].
// Rounding: P -> bf16 for the PV product, normaliser from fp32 P, o -> bf16, then
// bf16(o * sigmoid(gate)).
// One block per (head, token); 256 threads, each owning one output dim.
// ---------------------------------------------------------------------------------------------
#include "indexer.cuh"
// Local heads: grid.x = local query heads NH (8 per KV head), cache rows hold NH/8 KV heads.
// sel: selected indexer blocks [T][512] (used only past the dense limit, see indexer.cuh).
__global__ void __launch_bounds__(256) k_attn_decode(const bf16* __restrict__ q, const bf16* __restrict__ gate, int gate_tok,
                                                     const bf16* __restrict__ kv, const int* __restrict__ pos,
                                                     bf16* __restrict__ out, const int* __restrict__ sel,
                                                     const int* __restrict__ slot = nullptr, int maxlen = 0) { pdl_enter();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, NH = gridDim.x, KVROW = NH / 8 * 512;
    const int kvh = h / 8;
    const int np = pos[t] + 1;                                  // visible tokens
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * KVROW;        // this sequence's cache
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    const int n = qsa_count(np);                                // attended tokens
    __shared__ float qs[256];
    __shared__ float sc[256];
    __shared__ float sh[32];
    qs[d] = b2f(q[((size_t)t * NH + h) * 256 + d]);
    __syncthreads();
    float m = -INFINITY, l = 0.f, acc = 0.f;
    const int lane = d & 31, warp = d >> 5;
    for (int base = 0; base < n; base += 256) {
        int cnt = min(256, n - base);
        // scores: each warp handles a subset of tokens
        for (int j = warp; j < cnt; j += 8) {
            const bf16* k = kv + (size_t)qsa_row(ts, np, base + j) * KVROW + kvh * 512;
            float s = 0.f;
            for (int e = lane; e < 256; e += 32) s += qs[e] * b2f(k[e]);
            s = warp_sum(s);
            if (lane == 0) sc[j] = s * 0.0625f;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int j = d; j < cnt; j += 256) mx = fmaxf(mx, sc[j]);
        mx = warp_max(mx);
        if (lane == 0) sh[warp] = mx;
        __syncthreads();
        mx = sh[0];
        for (int w = 1; w < 8; w++) mx = fmaxf(mx, sh[w]);
        float new_m = fmaxf(m, mx);
        float scale = __expf(m - new_m);
        acc *= scale; l *= scale;
        float lsum = 0.f;
        for (int j = 0; j < cnt; j++) {
            float p = __expf(sc[j] - new_m);
            lsum += p;
            acc += rb(p) * b2f(kv[(size_t)qsa_row(ts, np, base + j) * KVROW + kvh * 512 + 256 + d]);
        }
        l += lsum; m = new_m;
        __syncthreads();
    }
    float o = rb(acc / l);
    float g = b2f(gate[(size_t)t * gate_tok + h * 512 + d]);
    out[((size_t)t * NH + h) * 256 + d] = f2b(o * sigmoidf_(g));
}

// ---- Split attention (flash-decoding style), same results for a row whatever the step holds.
// Keys of a row are cut into pieces of ATT_PIECE; block (kv head g, row t, piece s) stages the piece's
// keys and values in shared memory once for the 8 query heads of g, and writes per head the partial
// max, sum and weighted values. k_attn_combine merges the pieces in order (deterministic).
constexpr int ATT_PIECE = 32, ATT_MAXP = (2051 + ATT_PIECE - 1) / ATT_PIECE + 1;  // >= pieces of any row
__global__ void __launch_bounds__(256) k_attn_split(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                    const int* __restrict__ pos, const int* __restrict__ sel,
                                                    const int* __restrict__ slot, int maxlen, int NH,
                                                    float* __restrict__ part, int exact) { pdl_enter();
    const int g = blockIdx.x, t = blockIdx.y, pc = blockIdx.z, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int NKVL = gridDim.x, KVROW = NKVL * 512;
    const int np = pos[t] + 1, n = qsa_count(np), j0 = pc * ATT_PIECE;
    if (j0 >= n) return;
    const int cnt = min(ATT_PIECE, n - j0);
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * KVROW;
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    __shared__ __align__(16) bf16 ks[ATT_PIECE][256], vs[ATT_PIECE][256];
    __shared__ float sc[8][ATT_PIECE];
    // stage: 16-byte loads, 32 per key row (k then v)
    for (int i = d; i < cnt * 32; i += 256) {
        int j = i / 32, c = i % 32;
        const uint4* src = reinterpret_cast<const uint4*>(kv + (size_t)qsa_row(ts, np, j0 + j) * KVROW + g * 512);
        reinterpret_cast<uint4*>(ks[j])[c] = src[c];
        reinterpret_cast<uint4*>(vs[j])[c] = src[32 + c];
    }
    __syncthreads();
    // scores: warp w = query head g*8 + w, lanes over the 256 dims (8 per lane), same sum order as k_attn_decode
    const int h = g * 8 + warp;
    float qv[8];
#pragma unroll
    for (int e = 0; e < 8; e++) qv[e] = b2f(q[((size_t)t * NH + h) * 256 + lane + 32 * e]);
    // four keys at a time: independent chains, each with the same sum order as one key alone
    int j = 0;
    for (; j + 4 <= cnt; j += 4) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int e = 0; e < 8; e++)
#pragma unroll
            for (int u = 0; u < 4; u++) s[u] += qv[e] * b2f(ks[j + u][lane + 32 * e]);
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < 4; u++) s[u] += __shfl_xor_sync(0xffffffff, s[u], o);
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < 4; u++) sc[warp][j + u] = s[u] * 0.0625f;
        }
    }
    for (; j < cnt; j++) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) s += qv[e] * b2f(ks[j][lane + 32 * e]);
        s = warp_sum(s);
        if (lane == 0) sc[warp][j] = s * 0.0625f;
    }
    __syncthreads();
    // per head: piece max, probabilities, partial sums; thread d owns output dim d for every head
    // the 8 heads interleaved; each head's chain over the keys is unchanged
    float* out = part + (((size_t)t * NH + g * 8) * ATT_MAXP + pc) * 258;
    float mx[8], l[8], acc[8];
#pragma unroll
    for (int w = 0; w < 8; w++) {
        mx[w] = -INFINITY;
        for (int jj = 0; jj < cnt; jj++) mx[w] = fmaxf(mx[w], sc[w][jj]);
        l[w] = 0.f; acc[w] = 0.f;
    }
    for (int jj = 0; jj < cnt; jj++) {
        const float v = b2f(vs[jj][d]);
#pragma unroll
        for (int w = 0; w < 8; w++) {
            float p = __expf(sc[w][jj] - mx[w]);
            l[w] += p;
            acc[w] += (exact ? p : rb(p)) * v;  // exact: fp32 probabilities (reference measurement)
        }
    }
#pragma unroll
    for (int w = 0; w < 8; w++) {
        float* o = out + (size_t)w * ATT_MAXP * 258;
        o[2 + d] = acc[w];
        if (d == 0) { o[0] = mx[w]; o[1] = l[w]; }
    }
}
__global__ void __launch_bounds__(256) k_attn_combine(const float* __restrict__ part, const bf16* __restrict__ gate, int gate_tok,
                                                      const int* __restrict__ pos, bf16* __restrict__ out) { pdl_enter();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, NH = gridDim.x;
    const int np = pos[t] + 1, P = (qsa_count(np) + ATT_PIECE - 1) / ATT_PIECE;
    const float* p = part + ((size_t)t * NH + h) * ATT_MAXP * 258;
    float M = -INFINITY;
    for (int i = 0; i < P; i++) M = fmaxf(M, p[i * 258]);
    float l = 0.f, acc = 0.f;
    for (int i = 0; i < P; i++) {
        float sc = __expf(p[i * 258] - M);
        l += p[i * 258 + 1] * sc;
        acc += p[i * 258 + 2 + d] * sc;
    }
    float o = rb(acc / l);
    float g = b2f(gate[(size_t)t * gate_tok + h * 512 + d]);
    out[((size_t)t * NH + h) * 256 + d] = f2b(o * sigmoidf_(g));
}
