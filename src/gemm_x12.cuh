#pragma once
#include <cuda_runtime.h>
#include "kernels.cuh"
#include <algorithm>
#include <type_traits>
#include <map>
#include <utility>
#include <stdexcept>

namespace x12 {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
constexpr int experts = 256, hidden = 2048, threads = 256;

// Stable counting sort. Each 256-pair tile computes its histogram and a rank
// within each bin. Equal keys are ordered first by warp, then by lane.
static __global__ void histogram(const int* ids, int pairs, int kl, int koff,
                                 int* hist, int* rank) { pdl_enter();
    __shared__ int counts[8][experts];
    int i = threadIdx.x, p = blockIdx.x * threads + i, warp = i / 32, lane = i % 32;
    for (int w = 0; w < 8; ++w) counts[w][i] = 0;
    __syncthreads();
    int key = p < pairs ? ids[(p / kl) * 8 + koff + p % kl] : experts;
    unsigned peers = __match_any_sync(0xffffffffu, key);
    if (p < pairs && lane == __ffs(peers) - 1) counts[warp][key] = __popc(peers);
    __syncthreads();
    if (p < pairs) {
        int n = __popc(peers & ((1u << lane) - 1));
        for (int w = 0; w < warp; ++w) n += counts[w][key];
        rank[p] = n;
    }
    int total = 0;
    for (int w = 0; w < 8; ++w) total += counts[w][i];
    hist[blockIdx.x * experts + i] = total;
}

static __global__ void prefix(int* hist, int tiles, int* start, int* heavy) { pdl_enter();
    __shared__ int totals[experts];
    int e = threadIdx.x, sum = 0;
    for (int j = 0; j < tiles; ++j) {
        int& h = hist[j * experts + e];
        int n = h;
        h = sum;
        sum += n;
    }
    totals[e] = sum;
    __syncthreads();
    if (e == 0) {
        int next = 0, nheavy = 0;
        for (int j = 0; j < experts; ++j) {
            start[j] = next;
            next += totals[j];
            if (totals[j] > 32) heavy[++nheavy] = j;
        }
        heavy[0] = nheavy;
        start[experts] = next;
    }
}

static __global__ void scatter(const int* ids, int pairs, int kl, int koff,
                               const int* hist, const int* rank, const int* start, int* list) { pdl_enter();
    int p = blockIdx.x * threads + threadIdx.x;
    if (p >= pairs) return;
    int e = ids[(p / kl) * 8 + koff + p % kl];
    list[start[e] + hist[blockIdx.x * experts + e] + rank[p]] = p;
}

// One lane rebuilds eight adjacent weights, four packed bf16 pairs in shared.
// Padding the shared row pitch separates the banks used by different MMA rows.
__device__ __forceinline__ void decode(PW W, int first, int valid, int k0, int width,
                                        int nr, uint32_t* sw, int pitch) {
    for (int j = threadIdx.x; j < nr * (width / 8); j += blockDim.x) {
        int r = j / (width / 8), k = (j % (width / 8)) * 8;
        uint2 sm = {};
        uint32_t nib = 0xffffffffu;
        if (r < valid && k0 + k < W.K) {
            size_t i = size_t(first + r) * W.K + k0 + k;
            sm = *reinterpret_cast<const uint2*>(W.sm + i);
            nib = *reinterpret_cast<const uint32_t*>(W.nb + i / 2);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            unsigned bytes = (a < 2 ? sm.x : sm.y) >> (16 * (a & 1));
            unsigned pair = 0;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                unsigned v = (bytes >> (8 * b)) & 255, n = (nib >> (8 * a + 4 * b)) & 15;
                unsigned bits = (v & 127) | ((v & 128) << 8) | ((W.base + n) << 7);
                pair |= (n == 15 ? 0u : bits) << (16 * b);
            }
            sw[r * pitch + k / 2 + a] = pair;
        }
    }
}

struct Acc { float v[4]; };
__device__ __forceinline__ void mma(Acc& d, uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.v[0]), "+f"(d.v[1]), "+f"(d.v[2]), "+f"(d.v[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldx is in elements and can be odd. Only take the pair load when aligned.
__device__ __forceinline__ uint32_t pair_at(const bf16* x, int k, int K) {
    if (k >= K) return 0;
    const bf16* p = x + k;
    if ((reinterpret_cast<uintptr_t>(p) & 3) == 0) return *reinterpret_cast<const uint32_t*>(p);
    return unsigned(__bfloat16_as_ushort(p[0])) | (unsigned(__bfloat16_as_ushort(p[1])) << 16);
}

enum Kind { dense, up, down };
template<Kind mode>
__device__ __forceinline__ const bf16* input(const bf16* x, int pair, int kl, int ld) {
    return x + size_t(mode == up ? pair / kl : pair) * ld;
}
template<Kind mode, class Out>
__device__ __forceinline__ void save(Out* y, int ld, int p, int r, float v,
                                     PW W, int first, const bf16* x) {
    if constexpr (mode != dense) {
        int row = first + r;
        for (int j = W.rp[row]; j < W.rp[row + 1]; ++j) {
            uint32_t e = W.es[j];
            v = fmaf(x12_escape_value(e), b2f(x[e >> 16]), v);
        }
    }
    if constexpr (mode == up) y[size_t(p) * ld + r] = f2b(v);
    else y[size_t(p) * ld + r] = v;
}

// Dense: eight warps along T, each warp computes 16 output rows, reusing X.
// Short expert lists: eight warps along rows, each warp computes 8 columns.
// All T fragments stay live across K. No token dimension in the launch grid.
template<Kind mode, int reps, class Out>
static __global__ void tiled(PW W, const bf16* X, int ldx, Out* Y, int ldy,
                             int count, int rows, int kl, const int* start, const int* list) { pdl_enter();
    constexpr int strips = mode == dense ? 2 : 1, nr = mode == dense ? 16 : 64;
    constexpr int kt = 128, pitch = kt / 2 + 4;
    __shared__ uint32_t sw[nr * pitch];
    int expert = blockIdx.y, r0 = blockIdx.x * nr, first = expert * rows;
    if constexpr (mode != dense) {
        count = start[expert + 1] - start[expert];
        if (!count || count > reps * 16) return;
        list += start[expert];
    }
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, quad = lane % 4;
    int wr = mode == dense ? 0 : warp * 8;
    Acc acc[reps][strips] = {};
    int pairs[reps][2];
    const bf16* x[reps][2];
#pragma unroll
    for (int a = 0; a < reps; ++a) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int t = (mode == dense ? warp + 8 * a : a) * 16 + group + 8 * h;
            int p = t >= count ? -1 : (mode == dense ? t : list[t]);
            pairs[a][h] = p;
            x[a][h] = input<mode>(X, max(0, p), kl, ldx);
        }
    }
    for (int k0 = 0; k0 < W.K; k0 += kt) {
        decode(W, first + r0, rows - r0, k0, kt, nr, sw, pitch);
        __syncthreads();
        for (int k = 0; k < min(kt, W.K - k0); k += 16) {
            int col = k0 + k + quad * 2;
            uint32_t b0[strips], b1[strips];
#pragma unroll
            for (int n = 0; n < strips; ++n) {
                const uint32_t* b = sw + (wr + 8 * n + group) * pitch + k / 2 + quad;
                b0[n] = b[0]; b1[n] = b[4];
            }
#pragma unroll
            for (int a = 0; a < reps; ++a) {
                if ((mode == dense ? warp + 8*a : a) * 16 >= count) continue;
                uint32_t a0 = pair_at(x[a][0], col, W.K), a1 = pair_at(x[a][1], col, W.K);
                uint32_t a2 = pair_at(x[a][0], col + 8, W.K), a3 = pair_at(x[a][1], col + 8, W.K);
#pragma unroll
                for (int n = 0; n < strips; ++n) mma(acc[a][n], a0,a1,a2,a3,b0[n],b1[n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < reps; ++a)
#pragma unroll
        for (int n = 0; n < strips; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + wr + n * 8 + quad * 2 + i % 2, h = i / 2;
                if (pairs[a][h] >= 0 && r < rows)
                    save<mode>(Y, ldy, pairs[a][h], r, acc[a][n].v[i], W, first, x[a][h]);
            }
}

// For long expert lists keep eight complete weight rows resident and sweep
// arbitrary numbers of token tiles. Down can also span multiple 2048-wide
// K panels: its public output is fp32 and can carry the partial sum.
template<Kind mode, class Out>
__device__ __forceinline__ void resident_panel(PW W, const bf16* X, Out* Y, int rows, int kl,
                     int e, int r0, int count, const int* list, uint32_t* sw) {
    int group = (threadIdx.x % 32) / 4, quad = threadIdx.x % 4;
    int width = min(2048, (W.K + 15) / 16 * 16), pitch = width / 2 + 4;
    for (int k0 = 0; k0 < W.K; k0 += width) {
        decode(W, e * rows + r0, rows - r0, k0, width, 8, sw, pitch);
        __syncthreads();
        for (int t = (threadIdx.x / 32) * 16; t < count; t += 8 * 16) {
            int p[2];
            const bf16* x[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int j = t + group + h * 8;
                p[h] = j < count ? list[j] : -1;
                x[h] = input<mode>(X, max(0, p[h]), kl, W.K);
            }
            Acc d = {};
            if constexpr (mode == down) {
                if (k0) for (int i = 0; i < 4; ++i) {
                    int r = r0 + quad * 2 + i % 2;
                    if (p[i/2] >= 0 && r < rows) d.v[i] = Y[size_t(p[i/2]) * rows + r];
                }
            }
            for (int k = 0; k < min(width, W.K - k0); k += 16) {
                int c = k0 + k + quad * 2;
                const uint32_t* b = sw + group * pitch + k / 2 + quad;
                mma(d, pair_at(x[0],c,W.K), pair_at(x[1],c,W.K), pair_at(x[0],c+8,W.K),
                    pair_at(x[1],c+8,W.K), b[0], b[4]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + quad * 2 + i % 2, h = i / 2;
                if (p[h] < 0 || r >= rows) continue;
                if constexpr (mode == down) {
                    if (k0 + width < W.K) {
                        Y[size_t(p[h]) * rows + r] = d.v[i];
                        continue;
                    }
                }
                save<mode>(Y, rows, p[h], r, d.v[i], W, e * rows, x[h]);
            }
        }
        __syncthreads();
    }
}

template<Kind mode, class Out>
static __global__ void long_list(PW W, const bf16* X, Out* Y, int rows, int kl,
                                 const int* start, const int* list, const int* heavy) { pdl_enter();
    extern __shared__ uint32_t sw[];
    int panels = (rows + 7) / 8, tasks = heavy[0] * panels;
    for (int i = blockIdx.x; i < tasks; i += gridDim.x) {
        int e = heavy[1 + i / panels];
        resident_panel<mode>(W, X, Y, rows, kl, e, (i % panels) * 8,
                             start[e+1] - start[e], list + start[e], sw);
    }
}

// Heavy experts' token lists cut in chunks of 128 tokens: one task is one
// 8-row panel times one chunk, so long lists spread over more CTAs. Each
// output element is still computed by one task with the whole K chain in
// increasing k16 steps then its escapes in order (W.K <= 2048: one resident
// panel), as in resident_panel, so results do not change.
static __global__ void heavy_tasks(const int* start, const int* heavy, int panels, int* off) { pdl_enter();
    if (threadIdx.x || blockIdx.x) return;
    int n = heavy[0], o = 0;
    for (int i = 0; i < n; i++) {
        off[i] = o;
        int e = heavy[1 + i], c = start[e + 1] - start[e];
        o += panels * ((c + 127) / 128);
    }
    off[n] = o;
}

template<Kind mode, class Out>
static __global__ void long_split(PW W, const bf16* X, Out* Y, int rows, int kl,
                                  const int* start, const int* list, const int* heavy,
                                  const int* off) { pdl_enter();
    extern __shared__ uint32_t sw[];
    const int panels = (rows + 7) / 8, n = heavy[0], tasks = off[n];
    const int width = (W.K + 15) / 16 * 16, pitch = width / 2 + 4;
    int group = (threadIdx.x % 32) / 4, quad = threadIdx.x % 4;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (off[mid] <= task) lo = mid; else hi = mid - 1;
        }
        const int e = heavy[1 + lo], local = task - off[lo];
        const int r0 = (local % panels) * 8, tb = (local / panels) * 128;
        const int te = min(start[e + 1] - start[e], tb + 128);
        const int* lst = list + start[e];
        decode(W, e * rows + r0, rows - r0, 0, width, 8, sw, pitch);
        __syncthreads();
        for (int t = tb + (threadIdx.x / 32) * 16; t < te; t += 8 * 16) {
            int p[2];
            const bf16* x[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int j = t + group + h * 8;
                p[h] = j < te ? lst[j] : -1;
                x[h] = input<mode>(X, max(0, p[h]), kl, W.K);
            }
            Acc d = {};
            for (int k = 0; k < W.K; k += 16) {
                int c = k + quad * 2;
                const uint32_t* b = sw + group * pitch + k / 2 + quad;
                mma(d, pair_at(x[0],c,W.K), pair_at(x[1],c,W.K), pair_at(x[0],c+8,W.K),
                    pair_at(x[1],c+8,W.K), b[0], b[4]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + quad * 2 + i % 2, h = i / 2;
                if (p[h] < 0 || r >= rows) continue;
                save<mode>(Y, rows, p[h], r, d.v[i], W, e * rows, x[h]);
            }
        }
        __syncthreads();
    }
}

// One CTA per 32 rows. Broadcast four escapes per row at a time to all T.
// Rows with no entries never touch Y.
static __global__ void escapes(PW W, const bf16* X, int ldx, int T, float* Y, int ldy) { pdl_enter();
    __shared__ uint32_t entry[4][32];
    __shared__ int length[32], longest;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r = blockIdx.x * 32 + lane;
    int begin = 0, len = 0;
    if (!warp) {
        if (r < W.rows) { begin = W.rp[r]; len = W.rp[r+1] - begin; }
        length[lane] = len;
        int m = len;
        for (int d = 16; d; d >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, d));
        if (!lane) longest = m;
    }
    __syncthreads();
    for (int j = 0; j < longest; j += 4) {
        if (!warp) for (int i = 0; i < 4 && j+i < len; ++i) entry[i][lane] = W.es[begin+j+i];
        __syncthreads();
        int n = min(4, length[lane] - j);
        if (n > 0) for (int t = warp; t < T; t += blockDim.x / 32) {
            float& out = Y[size_t(t) * ldy + r];
            float v = out;
            for (int i = 0; i < n; ++i) {
                uint32_t e = entry[i][lane];
                v = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v);
            }
            out = v;
        }
        __syncthreads();
    }
}

// Each panel is 32 bf16 elements wide. A vector is one 16-byte ldmatrix
// row. For eight consecutive rows at one logical column, the swizzle maps
// the eight vectors to disjoint groups of four shared-memory banks.
__device__ __forceinline__ int panel_offset(int row, int vec) {
    return 4 * row + (vec ^ ((row >> 1) & 3));
}

struct Packed8 {
    uint2 signs;
    unsigned nibbles;
};

__device__ __forceinline__ uint4 unpack_vector(Packed8 p, unsigned base) {
    unsigned pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned src = i < 2 ? p.signs.x : p.signs.y;
        unsigned sm = __byte_perm(src, 0u, (i & 1) ? 0x4342 : 0x4140);
        unsigned n = p.nibbles >> (8 * i);
        unsigned codes = (n & 15u) | ((n & 240u) << 12);
        unsigned exp = codes + base * 0x00010001u;
        unsigned bits = (sm & 0x007f007fu) | ((sm & 0x00800080u) << 8) | (exp << 7);
        // Adding one to nibble 15 sets bit 4 in that halfword only.
        unsigned escape = ((codes + 0x00010001u) >> 4) & 0x00010001u;
        pairs[i] = bits & ~(escape * 0xffffu);
    }
    return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

template<int M, int NT, bool full>
__device__ __forceinline__ void stage_x(uint4* shared, const bf16* X, int ld,
                                        int t0, int T, int k0, int K) {
#pragma unroll
    for (int j = threadIdx.x; j < M * 4; j += NT) {
        int row = j / 4, vec = j % 4, k = k0 + vec * 8;
        uint4* dst = shared + panel_offset(row, vec);
        if (!full && (t0 + row >= T || k >= K)) {
            *dst = make_uint4(0, 0, 0, 0);
            continue;
        }
        const bf16* src = X + size_t(t0 + row) * ld + k;
        if (full || (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(addr), "l"(src) : "memory");
        } else {
            // PW guarantees K % 8 == 0. Even the last valid vector is full.
            *dst = make_uint4(pair_at(src, 0, 8), pair_at(src, 2, 8),
                              pair_at(src, 4, 8), pair_at(src, 6, 8));
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int N, int NT, bool full>
__device__ __forceinline__ void fetch_weights(PW W, int r0, int k0,
                                               Packed8 (&p)[N * 4 / NT]) {
    static_assert(N * 4 % NT == 0);
#pragma unroll
    for (int i = 0; i < N * 4 / NT; ++i) {
        int j = i * NT + threadIdx.x, row = r0 + j / 4, k = k0 + (j % 4) * 8;
        p[i] = {make_uint2(0, 0), 0xffffffffu};
        if (full || (row < W.rows && k < W.K)) {
            size_t pos = size_t(row) * W.K + k;
            p[i].signs = *reinterpret_cast<const uint2*>(W.sm + pos);
            p[i].nibbles = *reinterpret_cast<const unsigned*>(W.nb + pos / 2);
        }
    }
}

template<int N, int NT>
__device__ __forceinline__ void stage_weights(uint4* shared, unsigned base,
                                               const Packed8 (&p)[N * 4 / NT]) {
#pragma unroll
    for (int i = 0; i < N * 4 / NT; ++i) {
        int j = i * NT + threadIdx.x;
        shared[panel_offset(j / 4, j % 4)] = unpack_vector(p[i], base);
    }
}

__device__ __forceinline__ uint4 matrix4(const uint4* shared, int row, int vec) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(shared + panel_offset(row, vec)));
    uint4 f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "r"(addr) : "memory");
    return f;
}

template<int WM, int WN>
__device__ __forceinline__ void compute_panel(const uint4* a, const uint4* b,
        int wt, int wr, Acc (&acc)[WM / 16][WN / 8]) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int kvec = 0; kvec < 4; kvec += 2) {
        uint4 bf[WN / 16];
#pragma unroll
        for (int n = 0; n < WN / 16; ++n) {
            // The four 8x8 matrices are (n0,k0), (n0,k8), (n8,k0), (n8,k8).
            // W is stored as [output row][K], already column-major for B.
            bf[n] = matrix4(b, wr + 16*n + (lane & 7) + (lane / 16)*8,
                            kvec + ((lane / 8) & 1));
        }
#pragma unroll
        for (int m = 0; m < WM / 16; ++m) {
            uint4 af = matrix4(a, wt + m*16 + (lane & 15), kvec + lane / 16);
#pragma unroll
            for (int n = 0; n < WN / 16; ++n) {
                mma(acc[m][2*n], af.x, af.y, af.z, af.w, bf[n].x, bf[n].y);
                mma(acc[m][2*n+1], af.x, af.y, af.z, af.w, bf[n].z, bf[n].w);
            }
        }
    }
}

template<int M, int N, int WM, int WN, bool full>
__device__ __forceinline__ void panel_body(PW W, const bf16* X, int ldx, int T, float* out,
                                           int ld, int r0, int t0, uint4 (*a)[M * 4], uint4 (*b)[N * 4]) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    int panels = (W.K + 31) / 32;
    int k0 = (int(blockIdx.z) * panels / int(gridDim.z)) * 32;
    int end = ((int(blockIdx.z) + 1) * panels / int(gridDim.z)) * 32;
    Acc acc[WM / 16][WN / 8] = {};
    Packed8 next[N * 4 / NT];
    int stage = 0;
    stage_x<M,NT,full>(a[0], X, ldx, t0, T, k0, W.K);
    fetch_weights<N,NT,full>(W, r0, k0, next);
    stage_weights<N,NT>(b[0], W.base, next);
    for (;;) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        k0 += 32;
        if (k0 < end) {
            stage_x<M,NT,full>(a[stage ^ 1], X, ldx, t0, T, k0, W.K);
            fetch_weights<N,NT,full>(W, r0, k0, next);
        }
        compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
        if (k0 == end) break;
        stage ^= 1;
        stage_weights<N,NT>(b[stage], W.base, next);
    }
    out += size_t(blockIdx.z) * T * ld;
#pragma unroll
    for (int m = 0; m < WM / 16; ++m)
#pragma unroll
        for (int n = 0; n < WN / 8; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int t = t0 + wt + 16*m + lane/4 + 8*h;
                int r = r0 + wr + 8*n + 2*(lane%4);
                if (full || (t < T && r < W.rows)) {
                    float* dst = out + size_t(t)*ld + r;
                    if (full || (r + 1 < W.rows && (reinterpret_cast<uintptr_t>(dst) & 7) == 0))
                        *reinterpret_cast<float2*>(dst) = make_float2(acc[m][n].v[2*h], acc[m][n].v[2*h+1]);
                    else {
                        dst[0] = acc[m][n].v[2*h];
                        if (r + 1 < W.rows) dst[1] = acc[m][n].v[2*h+1];
                    }
                }
            }
}

template<int M, int N, int WM, int WN>
static __global__ void panel_gemm(PW W, const bf16* X, int ldx, int T, float* out, int ld) { pdl_enter();
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    // Consecutive CTAs consume the same weight rows at different token tiles.
    // The full lm_head is much larger than L2. Its active row panel can fit.
    unsigned tile = blockIdx.x + blockIdx.y * gridDim.x;
    int r0 = (tile / gridDim.y) * N, t0 = (tile % gridDim.y) * M;
    bool interior = W.rows - r0 >= N && T - t0 >= M;
    bool aligned = W.K%32 == 0 && ldx%8 == 0 && ld%2 == 0 &&
                   (reinterpret_cast<uintptr_t>(X) & 15) == 0 &&
                   (reinterpret_cast<uintptr_t>(out) & 7) == 0;
    if (interior && aligned)
        panel_body<M,N,WM,WN,true>(W,X,ldx,T,out,ld,r0,t0,a,b);
    else
        panel_body<M,N,WM,WN,false>(W,X,ldx,T,out,ld,r0,t0,a,b);
}

// Each lane owns one row and four tokens. Reuse an escape across those
// tokens and keep each sum in a register until all corrections are applied.
template<bool split>
static __global__ void finish_dense(PW W, const bf16* X, int ldx, int T,
                                    const float* parts, int slices, float* Y, int ldy) { pdl_enter();
    int r = blockIdx.x * 32 + threadIdx.x % 32;
    int t0 = blockIdx.y * 32 + threadIdx.x / 32;
    if (r >= W.rows || t0 >= T) return;
    int begin = W.rp[r], end = W.rp[size_t(r)+1];
    if (!split && begin == end) return;
    float v[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + 8*i;
        if (t >= T) continue;
        if constexpr (split) {
            const float* p = parts + size_t(t)*W.rows + r;
            v[i] = p[0];
            for (int z = 1; z < slices; ++z)
                v[i] += p[size_t(z)*T*W.rows];
        } else v[i] = Y[size_t(t)*ldy + r];
    }
    for (int j = begin; j < end; ++j) {
        unsigned e = W.es[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t0 + 8*i;
            if (t < T) v[i] = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t0 + 8*i < T) Y[size_t(t0 + 8*i)*ldy + r] = v[i];
}

template<int M, int N, int WM, int WN>
inline void launch_dense(PW W, const bf16* X, int ldx, int T, float* Y, int ldy, cudaStream_t s) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int nx = (W.rows - 1)/N + 1, ny = (T - 1)/M + 1;
    int tiles = int(std::min<int64_t>(192, int64_t(nx)*ny));
    int slices = tiles >= 96 ? 1 : std::min({(192+tiles-1)/tiles, 16, std::max(1,W.K/256)});
    dim3 grid(nx, ny, slices), finish((W.rows-1)/32+1, (T+31)/32);
    float* parts = nullptr;
    if (slices > 1)
        check(cudaMallocAsync(reinterpret_cast<void**>(&parts), size_t(slices)*T*W.rows*sizeof(float), s));
    try {
        panel_gemm<M,N,WM,WN><<<grid,NT,0,s>>>(W, X, ldx, T, parts ? parts : Y, parts ? W.rows : ldy);
        check(cudaGetLastError());
        if (parts) finish_dense<true><<<finish,256,0,s>>>(W,X,ldx,T,parts,slices,Y,ldy);
        else finish_dense<false><<<finish,256,0,s>>>(W,X,ldx,T,nullptr,1,Y,ldy);
        check(cudaGetLastError());
    } catch (...) {
        if (parts) cudaFreeAsync(parts, s);
        throw;
    }
    if (parts) check(cudaFreeAsync(parts, s));
}
// bf16 output: the escapes of each row added in order (as finish_dense<false>), then one rounding to bf16 (as
// k_f2b_rows of engine.cu), in one pass over the fp32 panel output Y [T][W.rows] instead of two.
static __global__ void finish_f2b(PW W, const bf16* X, int ldx, int T, const float* Y, bf16* Z, int ldz) { pdl_enter();
    int r = blockIdx.x * 32 + threadIdx.x % 32;
    int t0 = blockIdx.y * 32 + threadIdx.x / 32;
    if (r >= W.rows || t0 >= T) return;
    int begin = W.rp[r], end = W.rp[size_t(r)+1];
    float v[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + 8*i;
        if (t < T) v[i] = Y[size_t(t)*W.rows + r];
    }
    for (int j = begin; j < end; ++j) {
        unsigned e = W.es[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t0 + 8*i;
            if (t < T) v[i] = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t0 + 8*i < T) Z[size_t(t0 + 8*i)*ldz + r] = __float2bfloat16_rn(v[i]);
}
// launch_dense into the fp32 buffer Y (ld W.rows) then finish_f2b into Z; false (nothing launched) when
// launch_dense would split K over slices
template<int M, int N, int WM, int WN>
inline bool launch_dense_bf16(PW W, const bf16* X, int ldx, int T, float* Y, bf16* Z, int ldz, cudaStream_t s) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int nx = (W.rows - 1)/N + 1, ny = (T - 1)/M + 1;
    int tiles = int(std::min<int64_t>(192, int64_t(nx)*ny));
    int slices = tiles >= 96 ? 1 : std::min({(192+tiles-1)/tiles, 16, std::max(1,W.K/256)});
    if (slices > 1) return false;
    dim3 grid(nx, ny, 1), finish((W.rows-1)/32+1, (T+31)/32);
    panel_gemm<M,N,WM,WN><<<grid,NT,0,s>>>(W, X, ldx, T, Y, W.rows);
    check(cudaGetLastError());
    finish_f2b<<<finish,256,0,s>>>(W,X,ldx,T,Y,Z,ldz);
    check(cudaGetLastError());
    return true;
}
} // namespace x12

// x12_gemm's choice of kernel for T > 8 rows, bf16 output through finish_f2b. false: not handled (the caller runs
// x12_gemm into Y and rounds Y itself).
inline bool x12_gemm_bf16(const PW& W, const bf16* X, int ldx, int T, float* Y, bf16* Z, int ldz, cudaStream_t s) {
    using namespace x12;
    if (T <= 8 || T > 1024 || !W.rows || W.K > 65535 || W.K % 8 != 0 || ldx < W.K || ldz < W.rows) return false;
    if (T <= 64 && W.rows <= 2048) return launch_dense_bf16<32,32,16,16>(W,X,ldx,T,Y,Z,ldz,s);
    else if (T <= 64) return launch_dense_bf16<64,64,32,32>(W,X,ldx,T,Y,Z,ldz,s);
    else if (W.rows <= 1024) return launch_dense_bf16<128,32,32,32>(W,X,ldx,T,Y,Z,ldz,s);
    else if (W.rows <= 2048 || W.K <= 256) return launch_dense_bf16<128,64,64,32>(W,X,ldx,T,Y,Z,ldz,s);
    else return launch_dense_bf16<128,128,64,32>(W,X,ldx,T,Y,Z,ldz,s);
}

inline void x12_gemm(const PW& W, const bf16* X, int ldx, int T, float* Y, int ldy, cudaStream_t s) {
    using namespace x12;
    require(T >= 0 && T <= 1024 && W.rows >= 0 && W.K > 0 && W.K <= 65535 &&
            W.K % 8 == 0 && ldx >= W.K && ldy >= W.rows, "x12_gemm: invalid shape or stride");
    if (!T || !W.rows) return;
    if (T <= 8) {
        tiled<dense,1><<<(W.rows-1)/16+1, threads, 0, s>>>(W,X,ldx,Y,ldy,T,W.rows,1,nullptr,nullptr);
        check(cudaGetLastError());
        escapes<<<(W.rows-1)/32+1, threads, 0, s>>>(W,X,ldx,T,Y,ldy);
        check(cudaGetLastError());
    } else if (T <= 64 && W.rows <= 2048) {
        launch_dense<32,32,16,16>(W,X,ldx,T,Y,ldy,s);
    } else if (T <= 64) {
        launch_dense<64,64,32,32>(W,X,ldx,T,Y,ldy,s);
    } else if (W.rows <= 1024) {
        launch_dense<128,32,32,32>(W,X,ldx,T,Y,ldy,s);
    } else if (W.rows <= 2048 || W.K <= 256) {
        launch_dense<128,64,64,32>(W,X,ldx,T,Y,ldy,s);
    } else {
        launch_dense<128,128,64,32>(W,X,ldx,T,Y,ldy,s);
    }
}

struct X12Workspace {
    X12Workspace() = default;
    X12Workspace(const X12Workspace&) = delete;
    X12Workspace& operator=(const X12Workspace&) = delete;

    // Allocate on the consuming stream. The workspace may be reused in stream
    // order, including for different KL and koff. No per-call allocation.
    void init(int maxT, cudaStream_t s = nullptr) {
        x12::require(maxT > 0 && maxT <= 1024, "X12Workspace: maxT must be 1..1024");
        int device;
        x12::check(cudaGetDevice(&device));
        if (storage) {
            x12::require(device == owner && stream == s && maxT <= capacity,
                         "X12Workspace: release before rebinding or growing");
            return;
        }
        int pairs = maxT * 8, tiles = (pairs + 255) / 256;
        size_t words = 2 * pairs + tiles * x12::experts + 3 * (x12::experts + 1);
        x12::check(cudaMallocAsync(reinterpret_cast<void**>(&storage), words * sizeof(int), s));
        capacity = maxT; owner = device; stream = s;
        list = storage; rank = list + pairs; hist = rank + pairs;
        start = hist + tiles * x12::experts;
        heavy = start + x12::experts + 1;
        off = heavy + x12::experts + 1;
    }

    // Call before destroying the stream to recycle memory immediately.
    void release() {
        if (!storage) return;
        int device;
        x12::check(cudaGetDevice(&device));
        x12::require(device == owner, "X12Workspace: release on owning device");
        x12::check(cudaFreeAsync(storage, stream));
        storage = list = rank = hist = start = heavy = off = nullptr;
        capacity = 0;
    }
    ~X12Workspace() {
        // The stream may have been destroyed by the time a thread exits.
        // cudaFree of an async allocation needs explicit completion first.
        if (!storage) return;
        int prev;
        if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(owner) == cudaSuccess) {
            if (cudaDeviceSynchronize() == cudaSuccess) cudaFree(storage);
            cudaSetDevice(prev);
        }
    }

    void group(const int* ids, int T, int kl, int koff, cudaStream_t s) {
        int device;
        x12::check(cudaGetDevice(&device));
        x12::require(storage && T <= capacity && s == stream && device == owner,
                     "X12Workspace: wrong capacity, stream or device");
        int pairs = T * kl, tiles = (pairs + 255) / 256;
        x12::histogram<<<tiles,256,0,s>>>(ids, pairs, kl, koff, hist, rank);
        x12::check(cudaGetLastError());
        x12::prefix<<<1,256,0,s>>>(hist, tiles, start, heavy);
        x12::check(cudaGetLastError());
        x12::scatter<<<tiles,256,0,s>>>(ids, pairs, kl, koff, hist, rank, start, list);
        x12::check(cudaGetLastError());
    }
    int* list = nullptr;
    int* start = nullptr;
    int* heavy = nullptr;
    int* off = nullptr;
private:
    int *storage = nullptr, *hist = nullptr, *rank = nullptr;
    int capacity = 0, owner = -1;
    cudaStream_t stream = nullptr;
};

// Fixed-signature API: independent scratch per host thread, device and stream.
inline X12Workspace& x12_workspace(cudaStream_t s) {
    thread_local std::map<std::pair<int,uintptr_t>, X12Workspace> cache;
    int device;
    x12::check(cudaGetDevice(&device));
    return cache[{device, reinterpret_cast<uintptr_t>(s)}];
}

namespace x12 {
template<Kind mode, class Out>
inline void grouped(const PW& W, const bf16* X, const int* ids, Out* Y, int T,
                    int rows, int kl, int koff, cudaStream_t s, X12Workspace& ws) {
    require(T >= 0 && T <= 1024 && kl > 0 && kl <= 8 && koff >= 0 && koff <= 8-kl &&
            rows > 0 && W.rows == int64_t(experts) * rows && W.K > 0 && W.K <= 65535 &&
            W.K % 8 == 0, "x12 MoE: invalid shape or top-8 slice");
    if (!T) return;
    ws.group(ids, T, kl, koff, s);
    tiled<mode,2><<<dim3((rows+63)/64, experts),threads,0,s>>>
        (W, X, W.K, Y, rows, 0, rows, kl, ws.start, ws.list);
    check(cudaGetLastError());
    int width = std::min(2048, (W.K+15)/16*16);
    size_t bytes = 8 * (width/2+4) * sizeof(uint32_t);
    if (W.K <= 2048) {
        heavy_tasks<<<1,32,0,s>>>(ws.start, ws.heavy, (rows+7)/8, ws.off);
        check(cudaGetLastError());
        long_split<mode><<<1024,threads,bytes,s>>>(W, X, Y, rows, kl, ws.start, ws.list,
                                                   ws.heavy, ws.off);
    } else {
        long_list<mode><<<256,threads,bytes,s>>>(W, X, Y, rows, kl, ws.start, ws.list, ws.heavy);
    }
    check(cudaGetLastError());
}
} // namespace x12

inline void x12_moe_up(const PW& W, const bf16* u, const int* ids, bf16* z, int T,
                       int R, int KL, int koff, cudaStream_t s, X12Workspace& ws) {
    x12::require(W.K == x12::hidden, "x12_moe_up: expected hidden size 2048");
    x12::grouped<x12::up>(W,u,ids,z,T,R,KL,koff,s,ws);
}
inline void x12_moe_down(const PW& W, const bf16* act, const int* ids, float* y, int T,
                         int I, int KL, int koff, cudaStream_t s, X12Workspace& ws) {
    x12::require(W.K == I, "x12_moe_down: I must match W.K");
    x12::grouped<x12::down>(W,act,ids,y,T,x12::hidden,KL,koff,s,ws);
}
inline void x12_moe_up(const PW& W, const bf16* u, const int* ids, bf16* z, int T,
                       int R, int KL, int koff, cudaStream_t s) {
    auto& ws = x12_workspace(s);
    if (!ws.list) ws.init(1024, s);
    x12_moe_up(W,u,ids,z,T,R,KL,koff,s,ws);
}
inline void x12_moe_down(const PW& W, const bf16* act, const int* ids, float* y, int T,
                         int I, int KL, int koff, cudaStream_t s) {
    auto& ws = x12_workspace(s);
    if (!ws.list) ws.init(1024, s);
    x12_moe_down(W,act,ids,y,T,I,KL,koff,s,ws);
}
