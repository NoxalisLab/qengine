// Sampling (temperature, top-k, top-p) with exact speculative acceptance.
//
// The MTP head proposes deterministic drafts (its argmax), i.e. a proposal distribution q = one-hot(d).
// The token x of a position is drawn from the model's filtered distribution p (temperature, top-k,
// top-p) by a fixed-order inverse-CDF walk with one uniform of that position, without looking at the
// draft; the draft is accepted iff d == x, and x is emitted in every case. So the emitted token follows
// p exactly, the draft is accepted with probability p(d) (the speculative-sampling rate for a one-hot
// q), and x is a function of (logits row, seed, position) only: whether a draft was proposed there, and
// which one, changes how many tokens a step yields, never which tokens.
//
// Every GPU holds the full logits rows (gathered) and draws the same random numbers (Philox, seeded per
// request and keyed by position), and every reduction runs in a fixed order: all GPUs pick the same
// tokens without exchanging them.
//
// Limits: top_k above SAMPLE_CAND is capped at SAMPLE_CAND; top-p without top-k keeps at most the
// SAMPLE_CAND most probable tokens (its mass target is still relative to the whole vocabulary); logits
// tied at the top-k boundary: exactly top_k tokens are kept, lowest token ids first.
#pragma once
#include <curand_kernel.h>

struct SampleParams { float temperature; int top_k; float top_p; unsigned long long seed; };

constexpr int SAMPLE_CAND = 1024;  // candidates kept for top-k / top-p (top_k is capped at this)

// Sampled drafts (QE_SAMPLED_DRAFTS=1, default off): for a sampled request with 0 < top_k <= QC, the MTP
// draft is drawn from the MTP head's own distribution q (temperature, top-k, top-p of the request) instead
// of being its argmax. Verification then accepts draft d with probability min(1, p(d)/q(d)) and on
// rejection samples the residual max(p - q, 0) (standard speculative sampling): the output still follows
// p exactly, but the token of a position then depends on the draft proposed there (and on whether there
// is one), so with this option a seed does not fix the output across schedules, concurrency or draft
// heads. q travels with each draft. (Coupled drafts, QE_COUPLED_DRAFTS, use the same q but keep the
// deterministic verification: see k_draft_pick and serve.cuh.)
constexpr int QC = 32;
struct QD { int n = 0; int tok[QC]; float p[QC]; int alt = -1; };  // n = 0: deterministic draft (q = one-hot); alt: the head's argmax when the draft is a coupled one
// diagnosis: rows with a draft: sum p(draft), sum p(top-1), count, rows whose draft is the top-1
__device__ float g_sstat[4];

__device__ __forceinline__ unsigned fkey(float f) {  // order-preserving float -> uint
    unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Gumbel noise of one token at one position: g = -log(-log(u)), u uniform in (0, 1) from Philox4x32-10 keyed
// by the request seed with counter (position, token id): the noise of a token depends neither on the other
// candidates nor on their order, so the target (k_sample) and the draft head (k_draft_pick) see the same g
// for the same token. u = (k + 0.5) / 2^52 with a 52-bit k: never 0 or 1, exact in double. The grid step
// 2^-52 bounds the error on any token's probability by about (candidates) * 2^-52 (< 1e-14 for 32).
__device__ __forceinline__ double gumbel_noise(unsigned long long seed, unsigned pos, unsigned tok) {
    unsigned c0 = pos, c1 = tok, c2 = 0x47554d42u, c3 = 0u, k0 = (unsigned)seed, k1 = (unsigned)(seed >> 32);
    for (int r = 0; r < 10; r++) {
        const unsigned long long p0 = (unsigned long long)0xD2511F53u * c0, p1 = (unsigned long long)0xCD9E8D57u * c2;
        const unsigned n0 = (unsigned)(p1 >> 32) ^ c1 ^ k0, n1 = (unsigned)p1, n2 = (unsigned)(p0 >> 32) ^ c3 ^ k1, n3 = (unsigned)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3; k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    const unsigned long long k = ((unsigned long long)(c0 >> 6) << 26) | (unsigned long long)(c1 >> 6);
    const double u = ((double)k + 0.5) * (1.0 / 4503599627370496.0);
    return -log(-log(u));
}

// One block (1024 threads) per row t. g: gathered logits [W][T][VLn] (see glogit). draft[t]: proposed
// token for row t, or -1 (no draft: just sample). out[t] = {token, accepted (0/1)}.
// rowsp (optional): parameters per row (several sequences sampled in one launch); rows with
// temperature <= 0 are skipped (greedy sequences of a shared step).
// gumbel != 0 (QE_COUPLED_DRAFTS=1): rows with 0 < top_k <= QC draw their token by the Gumbel-max rule,
// x = argmax over the kept candidates of log p_i + g_i (ties: lowest token id), an exact sample of p; the
// draft is accepted iff it is x, as for the walk.
__global__ void __launch_bounds__(1024) k_sample(const float* __restrict__ g, int T, int VLn, SampleParams sp,
                                                 const int* __restrict__ draft, const int* __restrict__ rowpos,
                                                 int* __restrict__ out, const SampleParams* __restrict__ rowsp = nullptr,
                                                 const int* __restrict__ qn = nullptr, const int* __restrict__ qtok = nullptr,
                                                 const float* __restrict__ qp = nullptr, int gumbel = 0) { pdl_enter();
    const int t = blockIdx.x, tid = threadIdx.x, NT = blockDim.x;
    if (rowsp) { sp = rowsp[t]; if (sp.temperature <= 0.f) return; }
    __shared__ float sh[32];
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int need;
    __shared__ unsigned ckey[SAMPLE_CAND];
    __shared__ int cidx[SAMPLE_CAND];
    __shared__ int ncand;
    __shared__ float wsum[1024];
    const float inv_t = 1.f / sp.temperature;
    auto z = [&](int i) { return rb(glogit(g, t, T, VLn, i)) * inv_t; };

    // max (fixed-order reduction)
    float mx = -INFINITY;
    for (int i = tid; i < VOCAB; i += NT) mx = fmaxf(mx, z(i));
    mx = warp_max(mx);
    __syncthreads();
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    mx = sh[0];
    for (int w = 1; w < NT / 32; w++) mx = fmaxf(mx, sh[w]);
    __syncthreads();

    const int d = draft ? draft[t] : -1;
    curandStatePhilox4_32_10_t rng;
    curand_init(sp.seed, (unsigned long long)rowpos[t], 0, &rng);
    const float u_acc = curand_uniform(&rng), u_smp = curand_uniform(&rng);

    const bool full = sp.top_k <= 0 && sp.top_p >= 1.f;
    if (full) {
        // plain softmax sampling over the whole vocabulary: contiguous chunks per thread, fixed order
        const int chunk = (VOCAB + NT - 1) / NT, i0 = tid * chunk, i1 = min(VOCAB, i0 + chunk);
        float s = 0.f;
        for (int i = i0; i < i1; i++) s += __expf(z(i) - mx);
        wsum[tid] = s;
        __syncthreads();
        if (tid != 0) return;
        // thread 0: x ~ p by the inverse-CDF walk with u_smp (chunk sums, then inside the chunk), without
        // looking at the draft; the draft is accepted iff it is x. (Sampled drafts never come here: they
        // need top_k > 0.)
        float Z = 0.f;
        for (int j = 0; j < NT; j++) Z += wsum[j];
        float target = u_smp * Z, a = 0.f;
        int j = 0;
        for (; j < NT - 1; j++) {
            if (a + wsum[j] > target) break;
            a += wsum[j];
        }
        int c0 = min(VOCAB, j * chunk), c1 = min(VOCAB, c0 + chunk), pick = -1, last = -1;
        for (int i = c0; i < c1; i++) {
            float w = __expf(z(i) - mx);
            last = i;
            if (a + w > target) { pick = i; break; }
            a += w;
        }
        if (pick < 0) pick = last >= 0 ? last : VOCAB - 1;   // rounding at the end of the walk
        out[2 * t] = pick; out[2 * t + 1] = pick == d ? 1 : 0;
        return;
    }

    // ---- candidates: the C largest logits (C = top_k, or SAMPLE_CAND when only top-p is set) ----
    const int C = (sp.top_k > 0 && sp.top_k < SAMPLE_CAND) ? sp.top_k : SAMPLE_CAND;
    if (tid == 0) { prefix = 0; mask = 0; need = C; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < VOCAB; i += NT) { unsigned k = fkey(z(i)); if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u); }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, b = 255;
            for (; b > 0; b--) { if (acc + (int)hist[b] >= need) break; acc += hist[b]; }
            need -= acc; prefix |= (unsigned)b << shift; mask |= 255u << shift;
        }
        __syncthreads();
    }
    const unsigned thr = prefix;  // C-th largest key; take every key above it and the lowest indices equal to it
    __shared__ int n_gt, n_eq;
    __shared__ int ws[32];
    if (tid == 0) { n_gt = 0; n_eq = 0; }
    __syncthreads();
    const int gt_cap = C - need;
    for (int base = 0; base < VOCAB; base += NT) {
        int i = base + tid;
        unsigned k = i < VOCAB ? fkey(z(i)) : 0u;
        bool gt = i < VOCAB && k > thr, eq = i < VOCAB && k == thr;
        unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int lane = tid & 31, warp = tid >> 5;
        unsigned lt = (1u << lane) - 1;
        if (lane == 0) ws[warp] = (__popc(bg) << 16) | __popc(be);
        __syncthreads();
        int og = 0, oe = 0;
        for (int w = 0; w < warp; w++) { og += ws[w] >> 16; oe += ws[w] & 0xffff; }
        int rg = n_gt + og + __popc(bg & lt), re = n_eq + oe + __popc(be & lt);
        if (gt) { ckey[rg] = k; cidx[rg] = i; }
        if (eq && re < need) { ckey[gt_cap + re] = k; cidx[gt_cap + re] = i; }
        __syncthreads();
        if (tid == 0) {
            int tg = 0, te = 0;
            for (int w = 0; w < NT / 32; w++) { tg += ws[w] >> 16; te += ws[w] & 0xffff; }
            n_gt += tg; n_eq += te;
        }
        __syncthreads();
    }
    if (tid == 0) ncand = C;
    // bitonic sort of the candidates: key descending, index ascending
    for (int i = tid + C; i < SAMPLE_CAND; i += NT) { ckey[i] = 0u; cidx[i] = 0x7fffffff; }
    __syncthreads();
    for (int size = 2; size <= SAMPLE_CAND; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < SAMPLE_CAND; i += NT) {
                int j = i ^ stride;
                if (j > i) {
                    bool before = ckey[i] > ckey[j] || (ckey[i] == ckey[j] && cidx[i] < cidx[j]);  // i should precede j
                    bool up = (i & size) == 0;
                    if (up != before) { unsigned k = ckey[i]; ckey[i] = ckey[j]; ckey[j] = k; int x = cidx[i]; cidx[i] = cidx[j]; cidx[j] = x; }
                }
            }
            __syncthreads();
        }
    // full mass (only needed when top-p applies to the whole vocabulary, i.e. top_k disabled)
    float Zall = 0.f;
    if (sp.top_k <= 0) {
        const int chunk = (VOCAB + NT - 1) / NT, i0 = tid * chunk, i1 = min(VOCAB, i0 + chunk);
        float s = 0.f;
        for (int i = i0; i < i1; i++) s += __expf(z(i) - mx);
        wsum[tid] = s;
        __syncthreads();
        if (tid == 0) { float a = 0.f; for (int j = 0; j < NT; j++) a += wsum[j]; wsum[0] = a; }
        __syncthreads();
        Zall = wsum[0];
    }
    if (tid != 0) return;
    // thread 0: weights of the sorted candidates, top-p cut, then accept / sample (fixed order)
    const int n = ncand;
    float Zc = 0.f;
    for (int j = 0; j < n; j++) Zc += __expf(z(cidx[j]) - mx);
    const float Zref = sp.top_k <= 0 ? Zall : Zc;   // top-p is relative to the distribution after top-k
    int kept = n;
    if (sp.top_p < 1.f) {
        float a = 0.f, target = sp.top_p * Zref;
        for (int j = 0; j < n; j++) { a += __expf(z(cidx[j]) - mx); if (a >= target) { kept = j + 1; break; } }
    }
    float Zk = 0.f, pd = 0.f;
    for (int j = 0; j < kept; j++) { float w = __expf(z(cidx[j]) - mx); Zk += w; if (cidx[j] == d) pd = w; }
    if (d >= 0) {
        atomicAdd(&g_sstat[0], pd / Zk); atomicAdd(&g_sstat[1], __expf(z(cidx[0]) - mx) / Zk); atomicAdd(&g_sstat[2], 1.f);
        if (cidx[0] == d) atomicAdd(&g_sstat[3], 1.f);
    }
    const int nq = (qn && d >= 0) ? qn[t] : 0;
    if (nq > 0) {  // sampled draft: accept with probability min(1, p(d)/q(d)), else sample max(p - q, 0)
        const int* qt = qtok + (size_t)t * QC; const float* qv = qp + (size_t)t * QC;
        auto qof = [&](int tok) { for (int k = 0; k < nq; k++) if (qt[k] == tok) return qv[k]; return 0.f; };
        const float qd = qof(d);
        if (u_acc * qd * Zk < pd) { out[2 * t] = d; out[2 * t + 1] = 1; return; }
        float R = 0.f;
        for (int j = 0; j < kept; j++) R += fmaxf(__expf(z(cidx[j]) - mx) / Zk - qof(cidx[j]), 0.f);
        float target = u_smp * R, a = 0.f;
        int pick = -1, last = -1;
        for (int j = 0; j < kept; j++) {
            float r = fmaxf(__expf(z(cidx[j]) - mx) / Zk - qof(cidx[j]), 0.f);
            if (r <= 0.f) continue;
            last = cidx[j];
            if (a + r > target) { pick = cidx[j]; break; }
            a += r;
        }
        if (pick < 0) pick = last >= 0 ? last : cidx[0];
        out[2 * t] = pick; out[2 * t + 1] = 0;
        return;
    }
    if (gumbel && sp.top_k > 0 && sp.top_k <= QC) {   // same condition as the host's coupled drafts (serve.cuh)
        double best = 0.; int pick = -1;
        for (int j = 0; j < kept; j++) {
            const int i = cidx[j];
            const double sc = (double)(z(i) - mx) + gumbel_noise(sp.seed, (unsigned)rowpos[t], (unsigned)i);   // log p_i + g_i up to a constant
            if (pick < 0 || sc > best || (sc == best && i < pick)) { best = sc; pick = i; }
        }
        out[2 * t] = pick; out[2 * t + 1] = pick == d ? 1 : 0;
        return;
    }
    // deterministic draft, or none: x ~ p by the inverse-CDF walk over the kept candidates (sorted: logit
    // descending, token id ascending) with u_smp, without looking at the draft; accepted iff the draft is x
    float target = u_smp * Zk, a = 0.f;
    int pick = -1;
    for (int j = 0; j < kept; j++) {
        float w = __expf(z(cidx[j]) - mx);
        if (a + w > target) { pick = cidx[j]; break; }
        a += w;
    }
    if (pick < 0) pick = cidx[kept - 1];   // rounding at the end of the walk
    out[2 * t] = pick; out[2 * t + 1] = pick == d ? 1 : 0;
}

// Local top-K (K <= QC) of one GPU's slice of a logits row (rb-rounded values, ties: lowest index),
// out[row][QC][2] = {value, global index}. One block of 1024 threads per row (radix select as k_sample).
__global__ void __launch_bounds__(1024) k_topk_local(const float* __restrict__ logits, int VLn, int base, int K, float* __restrict__ out) { pdl_enter();
    const int t = blockIdx.x, tid = threadIdx.x, NT = blockDim.x;
    const float* lg = logits + (size_t)t * VLn;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int need, n_gt, n_eq;
    __shared__ int ws[32];
    __shared__ int cidx[QC];
    if (tid == 0) { prefix = 0; mask = 0; need = K; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < VLn; i += NT) { unsigned k = fkey(rb(lg[i])); if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u); }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, b = 255;
            for (; b > 0; b--) { if (acc + (int)hist[b] >= need) break; acc += hist[b]; }
            need -= acc; prefix |= (unsigned)b << shift; mask |= 255u << shift;
        }
        __syncthreads();
    }
    const unsigned thr = prefix;
    if (tid == 0) { n_gt = 0; n_eq = 0; }
    __syncthreads();
    const int gt_cap = K - need;
    for (int b0 = 0; b0 < VLn; b0 += NT) {
        int i = b0 + tid;
        unsigned k = i < VLn ? fkey(rb(lg[i])) : 0u;
        bool gt = i < VLn && k > thr, eq = i < VLn && k == thr;
        unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int lane = tid & 31, warp = tid >> 5;
        unsigned lt = (1u << lane) - 1;
        if (lane == 0) ws[warp] = (__popc(bg) << 16) | __popc(be);
        __syncthreads();
        int og = 0, oe = 0;
        for (int w = 0; w < warp; w++) { og += ws[w] >> 16; oe += ws[w] & 0xffff; }
        int rg = n_gt + og + __popc(bg & lt), re = n_eq + oe + __popc(be & lt);
        if (gt) cidx[rg] = i;
        if (eq && re < need) cidx[gt_cap + re] = i;
        __syncthreads();
        if (tid == 0) {
            int tg = 0, te = 0;
            for (int w = 0; w < NT / 32; w++) { tg += ws[w] >> 16; te += ws[w] & 0xffff; }
            n_gt += tg; n_eq += te;
        }
        __syncthreads();
    }
    if (tid < QC) {
        float* o = out + ((size_t)t * QC + tid) * 2;
        if (tid < K) { o[0] = rb(lg[cidx[tid]]); o[1] = (float)(cidx[tid] + base); } else { o[0] = -INFINITY; o[1] = -1.f; }
    }
}

// Draft of each row from the gathered local top-K lists g[W][n][QC][2]: rows with stoch[b] = 0 take the
// argmax (same value and tie rule as next_tokens); the others build q = softmax(v/temperature) over the
// top-k, cut at top-p (as k_sample), and walk it in k_sample's order (logit descending, id ascending):
//   stoch[b] = 1 (sampled draft): with a Philox (seed, pos[b]) number past those k_sample uses, and q is
//     returned for the min(1, p/q) verification;
//   stoch[b] = 2 (walk-coupled draft, comparison only): with the very uniform k_sample's walk uses at
//     position pos[b]. A weak coupling: the intervals of the two walks only line up while p and q rank
//     the tokens alike.
//   stoch[b] = 3 (Gumbel-coupled draft): d = argmax over q's kept candidates of log q_j + g_j with the
//     per-token noise k_sample uses at position pos[b] (gumbel_noise): the head's guess of the token the
//     target will draw. Both sides pick the same token with probability >= (1 - TV(p, q)) / (1 + TV(p, q)),
//     whatever the ranks of the tokens in p and q.
//   For 2 and 3, qn[b] = 0: the draft is verified as a deterministic one (accepted iff it is the drawn
//   token), so the emitted tokens do not depend on it; qtok[b][0] returns the head's argmax (statistics).
// One thread per row, fixed order: every GPU computes the same drafts and q.
__global__ void k_draft_pick(const float* __restrict__ g, int W, int n, int K, const SampleParams* __restrict__ sps,
                             const int* __restrict__ pos, const int* __restrict__ stoch, int* __restrict__ tok,
                             int* __restrict__ qn, int* __restrict__ qtok, float* __restrict__ qp) { pdl_enter();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    float v[2 * QC]; int id[2 * QC]; int m = 0;
    for (int w = 0; w < W; w++)
        for (int k = 0; k < K; k++) {
            const float* e = g + (((size_t)w * n + b) * QC + k) * 2;
            if (e[1] < 0.f) continue;
            float x = e[0]; int i = (int)e[1];
            int j = m++;
            while (j > 0 && (v[j - 1] < x || (v[j - 1] == x && id[j - 1] > i))) { v[j] = v[j - 1]; id[j] = id[j - 1]; j--; }
            v[j] = x; id[j] = i;
        }
    if (!stoch[b]) { tok[b] = id[0]; qn[b] = 0; return; }
    const SampleParams sp = sps[b];
    const int Kd = min(min(K, sp.top_k), m);
    const float inv_t = 1.f / sp.temperature, z0 = v[0] * inv_t;
    float wv[QC], Zc = 0.f;
    for (int j = 0; j < Kd; j++) { wv[j] = __expf(v[j] * inv_t - z0); Zc += wv[j]; }
    int kept = Kd;
    if (sp.top_p < 1.f) {
        float a = 0.f, target = sp.top_p * Zc;
        for (int j = 0; j < Kd; j++) { a += wv[j]; if (a >= target) { kept = j + 1; break; } }
    }
    float Zk = 0.f;
    for (int j = 0; j < kept; j++) Zk += wv[j];
    curandStatePhilox4_32_10_t rng;
    const bool coupled = stoch[b] >= 2;
    if (stoch[b] == 3) {
        double best = 0.; int pk = -1;
        for (int j = 0; j < kept; j++) {
            const double sc = (double)(v[j] * inv_t - z0) + gumbel_noise(sp.seed, (unsigned)pos[b], (unsigned)id[j]);
            if (pk < 0 || sc > best || (sc == best && id[j] < id[pk])) { best = sc; pk = j; }
        }
        tok[b] = id[pk]; qn[b] = 0; qtok[(size_t)b * QC] = id[0];
        return;
    }
    curand_init(sp.seed, (unsigned long long)pos[b], coupled ? 0 : 16, &rng);
    float u = curand_uniform(&rng);
    if (coupled) u = curand_uniform(&rng);   // k_sample's u_smp of this position (its second draw)
    float target = u * Zk, a = 0.f; int pick = kept - 1;
    for (int j = 0; j < kept; j++) { if (a + wv[j] > target) { pick = j; break; } a += wv[j]; }
    tok[b] = id[pick]; qn[b] = coupled ? 0 : kept;
    if (coupled) { qtok[(size_t)b * QC] = id[0]; return; }
    for (int j = 0; j < kept; j++) { qtok[(size_t)b * QC + j] = id[j]; qp[(size_t)b * QC + j] = wv[j] / Zk; }
}
