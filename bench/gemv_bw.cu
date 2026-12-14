// Memory-bandwidth probe for the new engine: y[m][n] = sum_k W[n][k] * x[m][k],
// W bf16 [N][K] row-major, x bf16 [M][K], fp32 accumulation, M = 1..8 tokens.
// Weights cycle through a 2 GiB pool so that nothing stays in L2.
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

template <int M>
__global__ void __launch_bounds__(256) gemv(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                            float* __restrict__ y, int N, int K) {
    // one warp per output row, 16-byte loads
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)warp * K);
    float acc[M] = {};
    for (int i = lane; i < K / 8; i += 32) {
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * K + i * 8);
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
        float v = acc[m];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(size_t)m * N + warp] = v;
    }
}

template <int M>
int run(const __nv_bfloat16* pool, size_t pool_elems, const __nv_bfloat16* x, float* y, int N, int K) {
    size_t mat = (size_t)N * K, nmat = pool_elems / mat;
    int blocks = (N * 32 + 255) / 256;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int w = 0; w < 3; w++) gemv<M><<<blocks, 256>>>(pool, x, y, N, K);
    int iters = 400;
    cudaEventRecord(a);
    for (int it = 0; it < iters; it++) gemv<M><<<blocks, 256>>>(pool + (it % nmat) * mat, x, y, N, K);
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b);
    double us = ms * 1000.0 / iters, gbs = mat * 2.0 / (us * 1e3);
    printf("N=%6d K=%5d M=%d  %8.2f us/call  %6.1f GB/s\n", N, K, M, us, gbs);
    return 0;
}

int main() {
    size_t pool_elems = (size_t)1 << 30;  // 2 GiB of bf16
    __nv_bfloat16 *pool, *x; float* y;
    CK(cudaMalloc(&pool, pool_elems * 2)); CK(cudaMalloc(&x, 8 * 8192 * 2)); CK(cudaMalloc(&y, 8 * 262144 * 4));
    CK(cudaMemset(pool, 0x3c, pool_elems * 2)); CK(cudaMemset(x, 0x3c, 8 * 8192 * 2));
    int shapes[][2] = {{8192, 2048}, {4096, 2048}, {2048, 4096}, {1024, 2048}, {2048, 512}, {124160, 2048}};
    for (auto& s : shapes) {
        run<1>(pool, pool_elems, x, y, s[0], s[1]);
        run<3>(pool, pool_elems, x, y, s[0], s[1]);
        run<8>(pool, pool_elems, x, y, s[0], s[1]);
    }
    return 0;
}
