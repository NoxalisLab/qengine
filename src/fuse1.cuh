// Kernel fusions of the whole-expert MoE path (decode steps of 2..5 rows). Exact
// by construction: every output element is computed by the same expression, in the same order, as on the unfused
// path; only which block computes it, and in which launch, changes.
//
// QE_FUSE_MOE=1:
//   - k_topk_place8 = k_router_topk (one warp per row, same code) then k_place8 (same code) in one block;
//   - k_gemv8_upact = k_gemv8<UP> + k_act8: a block computes the gate rows 4q..4q+3 (warps 0-3) and the matching
//     up rows 512+4q.. (warps 4-7) of an expert with the unchanged moe_group_rows dot products, rounds them to
//     bf16 as z was stored, and writes act = bf16(silu(gate) * up) as k_act8 did. The routed part of z is no
//     longer written (nothing else reads it).
// QE_FUSE_MOE=2: also the shared expert's [gate; up; gate logit] projection (k_pgemv<T> over 513 rows, one warp
//   per row, same lanes and order) in the first blocks of the same launch: its 65 blocks no longer run alone.
// QE_FUSE_MOE=3: also the shared expert's activation and down projection in the routed down launch (k_gemv8_downsh):
//   its first 256 blocks each recompute the T x 256 activations bf16(silu(gate) * up) from z into shared memory (the
//   k_silu_mul / k_shared_pack8 expression) and run the k_pgemv<T, float> body over the 2048 rows of the shared down
//   projection; the other blocks are k_gemv8<false,true> verbatim. The pack becomes k_pack8 (no activation part).
// QE_FUSE_CHECK=1 (test only): the unfused kernels also run on shadow buffers inside the step and every fused
//   result is compared bit for bit on device; the host exits on any difference.
#pragma once

static int g_fuse_moe = getenv("QE_FUSE_MOE") ? atoi(getenv("QE_FUSE_MOE")) : 3;  // default 3 since 14/12/2026; 2, 1 or 0 select fewer fusions
static int g_fuse_check = getenv("QE_FUSE_CHECK") ? atoi(getenv("QE_FUSE_CHECK")) : 0;

__global__ void k_topk_place8(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts,
                              int rank, int* __restrict__ g, int T) { pdl_enter();
    // ---- k_router_topk (parity 0), warp t = row t
    {
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t < T) {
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
    int side[8], ne = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) { side[k] = pid[k] & 1; ne += side[k] == 0; }
    for (int k = 7; k >= 0 && ne > 4; k--) if (side[k] == 0) { side[k] = 1; ne--; }
    for (int k = 7; k >= 0 && ne < 4; k--) if (side[k] == 1) { side[k] = 0; ne++; }
    if (lane < 8) {
        int c0 = 0, c1 = 4, slot = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { int sl = side[k] ? c1++ : c0++; if (k == lane) slot = sl; }
        float w = 0.f; int id = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == lane) { w = pw[k]; id = pid[k]; }
        ids[t * 8 + slot] = id;
        wts[t * 8 + slot] = w / picked_sum;
    }
    }
    }
    __syncthreads();  // ids of every row written (global memory, same block)
    // ---- k_place8
    __shared__ int used[256], local[256], subtotal[8];
    int i=threadIdx.x, w=i/32, lane=i%32;
    used[i]=0;
    __syncthreads();
    if(i<T*8) atomicAdd(used+ids[i],1);
    __syncthreads();
    unsigned active=__ballot_sync(~0u,used[i]!=0);
    if (!lane) subtotal[w]=__popc(active);
    __syncthreads();
    int idx=__popc(active&((1u<<lane)-1)), total=0;
    #pragma unroll
    for(int j=0;j<8;j++){ if(j<w) idx+=subtotal[j]; total+=subtotal[j]; }
    if(i==0){ g[0]=(total+1-rank)/2; }
    local[i]=-1;
    if(used[i] && (idx&1)==rank) {
        local[i]=idx/2;
        g[1+idx/2]=i;
        g[513+idx/2]=used[i];
    }
    used[i]=0;
    __syncthreads();
    if(i<T*8){
        int e=ids[i], j=local[e];
        g[620+i]=j>=0 ? i/8 : -1;
        if(j>=0) g[769+8*j+atomicAdd(used+e,1)]=i;
    }
}

// grid nsb + 512*M blocks. Blocks < nsb: shared projection rows (k_pgemv<M, bf16> body, W = Ws, y = ys).
// Other blocks as k_gemv8<true,true> (group = b / 128); block (group, q): warps 0-3 gate rows 4q+w, warps 4-7
// up rows 512+4q+w-4.
template <int M>
__global__ void __launch_bounds__(256) k_gemv8_upact(PW W, const bf16* x, const int* g, bf16* act,
                                                     PW Ws, bf16* __restrict__ ys, int ldys, int nsb) {
    KT_SCOPE();
    if ((int)blockIdx.x < nsb) {
        // ---- k_pgemv<M, bf16>(Ws, x, H, ys, ldys), verbatim
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
        if (row >= Ws.rows) return;
        const int K = Ws.K;
        const uint2* s2 = reinterpret_cast<const uint2*>(Ws.sm + (size_t)row * K);
        const uint32_t* n4 = reinterpret_cast<const uint32_t*>(Ws.nb + (size_t)row * (K / 2));
        const int ldx = H;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        constexpr int U = 4;
        for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
            uint2 sv[U]; uint32_t nv[U];
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
            for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= K / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], Ws.base, w);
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
        for (int e = Ws.rp[row] + lane; e < Ws.rp[row + 1]; e += 32) {
            uint32_t v = Ws.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[m]);
            if (lane == 0) ys[(size_t)m * ldys + row] = f2b(v);
        }
        return;
    }
    constexpr int IN = H, OUT = 1024;
    const int bx = blockIdx.x - nsb;
    int group = bx / (OUT/8);
    if (group >= g[0]) return;
    const int q4 = (bx % (OUT/8)) * 4, wp = threadIdx.x >> 5;
    int col = wp < 4 ? q4 + wp : 512 + q4 + (wp - 4);
    int row = g[1+group]*OUT+col, n = g[513+group], p = 769+8*group;
    int lane=threadIdx.x & 31;
    int slots[8], inputs[8];
    float sum[8];
    __shared__ float zr[8][5];
    __shared__ int zs[5];
    if (n==1) {
        slots[0]=g[p];
        inputs[0]=g[620+(slots[0])];
        moe_group_rows<IN>(W,row,x,IN,inputs,1,lane,sum,1);
        if (!lane) { zr[wp][0]=b2f(f2b(sum[0])); if (!wp) zs[0]=slots[0]; }
    } else {
        #pragma unroll
        for (int j=0;j<5;j++) {
            slots[j]=j<n ? g[p+j] : 0;
            inputs[j]=g[620+(slots[j])];
        }
        moe_group_rows<IN>(W,row,x,IN,inputs,n,lane,sum,min(n,5));
        if (!lane) {
            #pragma unroll
            for (int j=0;j<5;j++) if (j<n) { zr[wp][j]=b2f(f2b(sum[j])); if (!wp) zs[j]=slots[j]; }
        }
    }
    __syncthreads();
    // k_act8: a[p*512+j] = bf16(silu(z[p*1024+j]) * z[p*1024+512+j]) for the pairs of this expert
    if (threadIdx.x < 4 * 5) {
        const int c = threadIdx.x / 5, j = threadIdx.x % 5;
        if (j < min(n, 5)) act[zs[j]*512 + q4 + c] = f2b(siluf_(zr[c][j]) * zr[4 + c][j]);
    }
}

// grid nsd + 1024*M blocks. Blocks < nsd (= 2048*32/256): shared down rows, k_pgemv<M, float> body with x = the
// activations in shared memory (ldx 256) and y = ex (ldy H). Other blocks: k_gemv8<false,true> body, verbatim.
template <int M>
__global__ void __launch_bounds__(256) k_gemv8_downsh(PW W, const bf16* x, const int* g, float* dest,
                                                      PW Ws, const bf16* __restrict__ zsh, float* __restrict__ ys, int nsd) {
    KT_SCOPE();
    if ((int)blockIdx.x < nsd) {
        __shared__ __align__(16) bf16 xa[M * 256];
        for (int i = threadIdx.x; i < M * 256; i += blockDim.x) {  // k_silu_mul(zsh, ash, 256, 513) / k_shared_pack8
            const int r = i / 256, j = i % 256;
            float gt = b2f(zsh[(size_t)r * 513 + j]), v = b2f(zsh[(size_t)r * 513 + 256 + j]);
            xa[i] = f2b(siluf_(gt) * v);
        }
        __syncthreads();
        // ---- k_pgemv<M, float>(Ws, xa, 256, ys, H), verbatim
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
        if (row >= Ws.rows) return;
        const int K = Ws.K;
        const uint2* s2 = reinterpret_cast<const uint2*>(Ws.sm + (size_t)row * K);
        const uint32_t* n4 = reinterpret_cast<const uint32_t*>(Ws.nb + (size_t)row * (K / 2));
        const int ldx = 256; const bf16* xs = xa;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        constexpr int U = 4;
        for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
            uint2 sv[U]; uint32_t nv[U];
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
            for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= K / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], Ws.base, w);
#pragma unroll
            for (int m = 0; m < M; m++) {
                uint4 xv = *reinterpret_cast<const uint4*>(xs + (size_t)m * ldx + i * 8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 b = __bfloat1622float2(xp[j]);
                    acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
                }
            }
            }
        }
        for (int e = Ws.rp[row] + lane; e < Ws.rp[row + 1]; e += 32) {
            uint32_t v = Ws.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(xs[(size_t)m * ldx + c]), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[m]);
            if (lane == 0) ys[(size_t)m * H + row] = v;
        }
        return;
    }
    // ---- k_gemv8<false,true>, verbatim (block index shifted by nsd)
    constexpr int IN = 512, OUT = H;
    const int bx = blockIdx.x - nsd;
    int group = bx / (OUT/8);
    if (group >= g[0]) return;
    int col = (bx % (OUT/8))*8+(threadIdx.x>>5);
    int row = g[1+group]*OUT+col, n = g[513+group], p = 769+8*group;
    int lane=threadIdx.x & 31;
    int slots[8], inputs[8];
    float sum[8];
    if (n==1) {
        slots[0]=g[p];
        inputs[0]=slots[0];
        moe_group_rows<IN>(W,row,x,IN,inputs,1,lane,sum,1);
        if (!lane) dest[slots[0]*OUT+col]=sum[0];
        return;
    }
    #pragma unroll
    for (int j=0;j<5;j++) {
        slots[j]=j<n ? g[p+j] : 0;
        inputs[j]=slots[j];
    }
    moe_group_rows<IN>(W,row,x,IN,inputs,n,lane,sum,min(n,5));
    if (!lane) {
        #pragma unroll
        for (int j=0;j<5;j++) if (j<n) dest[slots[j]*OUT+col]=sum[j];
    }
}

// QE_MOE_STATS=1 (statistics only; one extra kernel per MoE layer, results unchanged): distinct routed experts
// (both ranks together) per whole-expert layer, by step rows T: g_mstat[2T] += distinct, g_mstat[2T+1] += 1.
static int g_moe_stats = getenv("QE_MOE_STATS") ? atoi(getenv("QE_MOE_STATS")) : 0;
__device__ unsigned long long g_mstat[2 * 9];
__global__ void k_moe_count(const int* ids, int T) { pdl_enter();
    __shared__ int used[256];
    const int i = threadIdx.x;
    used[i] = 0;
    __syncthreads();
    if (i < T * 8) used[ids[i]] = 1;
    __syncthreads();
    if (i == 0) { int n = 0; for (int e = 0; e < 256; e++) n += used[e]; atomicAdd(&g_mstat[2 * T], (unsigned long long)n); atomicAdd(&g_mstat[2 * T + 1], 1ull); }
}
static void moe_stats_print() {
    if (!g_moe_stats || g_rank) return;
    unsigned long long h[18]; CK(cudaMemcpyFromSymbol(h, g_mstat, sizeof h));
    std::string o = "moe distinct experts per layer (both ranks):"; char b[80];
    for (int T = 2; T <= 5; T++) if (h[2 * T + 1]) { snprintf(b, sizeof b, " T=%d %.3f (%llu layers)", T, (double)h[2 * T] / h[2 * T + 1], h[2 * T + 1]); o += b; }
    fprintf(stderr, "%s\n", o.c_str());
}

// ---- QE_FUSE_CHECK (test only) ------------------------------------------------------------------
struct FuseShadow { bf16 *z, *act, *zsh, *ash; float *wts, *y, *exs; int *ids, *g; int* bad; int* h_bad; long steps = 0; };
static FuseShadow g_fc;
static void fuse_check_alloc() {
    if (!g_fuse_check || g_fc.bad) return;
    auto al = [](size_t b) { void* p; CK(cudaMalloc(&p, b)); CK(cudaMemset(p, 0, b)); return p; };
    g_fc.z = (bf16*)al((size_t)DMAX * 9 * 1024 * 2 + 128); g_fc.act = (bf16*)al((size_t)DMAX * 9 * 512 * 2);
    g_fc.zsh = (bf16*)al((size_t)DMAX * 1024 * 2); g_fc.ash = (bf16*)al((size_t)DMAX * 512 * 2);
    g_fc.y = (float*)al((size_t)DMAX * 8 * H * 4); g_fc.exs = (float*)al((size_t)DMAX * 2 * H * 4);
    g_fc.wts = (float*)al(DMAX * 8 * 4); g_fc.ids = (int*)al(DMAX * 8 * 4); g_fc.g = (int*)al(((size_t)MOE_G + DMAX * 8 + 256) * 4);
    g_fc.bad = (int*)al(8 * 4); CK(cudaMallocHost(&g_fc.h_bad, 8 * 4));
}
// what 0: routed groups (counts, experts, owners, pair lists as sets), ids and weights; 1: act rows of the local
// pairs; 2: n bf16 values (shared projection)
__global__ void k_fc_cmp_moe(const int* g, const int* g2, const int* ids, const int* ids2, const float* w, const float* w2,
                             const bf16* act, const bf16* act2, int T, int* bad, int what) { pdl_enter();
    const int i = threadIdx.x;
    if (i == 0) atomicAdd(bad + 4 + what, 1);  // checks done
    if (what == 0) {
        if (i < T * 8 && (ids[i] != ids2[i] || __float_as_uint(w[i]) != __float_as_uint(w2[i]) || g[620 + i] != g2[620 + i])) atomicAdd(bad + 0, 1);
        if (i == 0 && g[0] != g2[0]) atomicAdd(bad + 0, 1);
        if (i < g[0]) {
            if (g[1 + i] != g2[1 + i] || g[513 + i] != g2[513 + i]) atomicAdd(bad + 0, 1);
            const int n = g[513 + i];
            for (int a = 0; a < n; a++) { int c = 0; for (int b = 0; b < n; b++) c += g2[769 + 8 * i + b] == g[769 + 8 * i + a]; if (c != 1) atomicAdd(bad + 0, 1); }
        }
    } else if (what == 1) {
        for (int p = 0; p < T * 8; p++) if (g[620 + p] >= 0)
            for (int j = i; j < 512; j += blockDim.x)
                if (*(const unsigned short*)&act[p * 512 + j] != *(const unsigned short*)&act2[p * 512 + j]) atomicAdd(bad + 1, 1);
    } else {
        for (int j = i; j < T * 513; j += blockDim.x)
            if (*(const unsigned short*)&act[j] != *(const unsigned short*)&act2[j]) atomicAdd(bad + 2, 1);
    }
}
// float results bit for bit: g != nullptr: routed down rows of the local pairs (T*8 rows of H); else n values. bad[3], bad[7]
__global__ void k_fc_cmp_f(const float* a, const float* b, const int* g, int T, int n, int* bad) { pdl_enter();
    const int i = threadIdx.x;
    if (i == 0) atomicAdd(bad + 7, 1);
    if (g) {
        for (int p = 0; p < T * 8; p++) if (g[620 + p] >= 0)
            for (int j = i; j < H; j += blockDim.x) if (__float_as_uint(a[p * H + j]) != __float_as_uint(b[p * H + j])) atomicAdd(bad + 3, 1);
    } else for (int j = i; j < n; j += blockDim.x) if (__float_as_uint(a[j]) != __float_as_uint(b[j])) atomicAdd(bad + 3, 1);
}
// after a step (graph replayed): any difference ends the process
static void fuse_check_step(cudaStream_t st) {
    if (!g_fuse_check || !g_fc.bad) return;
    CK(cudaMemcpyAsync(g_fc.h_bad, g_fc.bad, 8 * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int* b = g_fc.h_bad;
    g_fc.steps++;
    if (b[0] || b[1] || b[2] || b[3]) {
        fprintf(stderr, "rank %d: QE_FUSE_CHECK FAILED at step %ld: topk/place %d, up/act %d, shared up %d, down %d\n", g_rank, g_fc.steps, b[0], b[1], b[2], b[3]);
        fflush(stderr); _exit(3);
    }
    if (g_fc.steps % 100 == 0) fprintf(stderr, "rank %d: QE_FUSE_CHECK ok, %ld steps (layer checks: topk/place %d, up/act %d, shared up %d, down %d)\n", g_rank, g_fc.steps, b[4], b[5], b[6], b[7]);
}
