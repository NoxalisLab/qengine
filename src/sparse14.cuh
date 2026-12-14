#include <cub/block/block_radix_sort.cuh>
// QE_LAZY_AB admission 3 = compact, 4 = compact and compare with old sampler.
// Only used for a single refined segment. The union index belongs to the last
// refine call. Reuse across sequences or separate refine calls is invalid.
// QE_SPARSE_SAMPLE=1 (default on since 14/12/2026, 0 turns it off; Codex sparse14): solo sampled rows with the lazy head sample from the
// exact survivors (32 score/id pairs per rank); 2: also run the full sampler and exit on any difference.
static int sparse_mode = (getenv("QE_SPARSE_SAMPLE") ? atoi(getenv("QE_SPARSE_SAMPLE")) : 1)==2 ? 4 : (getenv("QE_SPARSE_SAMPLE") ? atoi(getenv("QE_SPARSE_SAMPLE")) : 1) ? 3 : 0;
struct SparseCounts {
    long timed=0, checked=0;
    void flush() { fprintf(stderr,"Sparse rows timed=%ld checked=%ld\n",timed,checked); }
};
static SparseCounts sparse_counts;
static float *sparse_send=nullptr;
using SparseKey = unsigned long long;
__global__ void sparse32(const float* lg, int width, int base, const SampleParams* params,
                         const int* ids, const unsigned* masks, const int* count, float* pairs) {
    static_assert(QC==32);
    using Sort = cub::BlockRadixSort<SparseKey,256,4>;
    __shared__ typename Sort::TempStorage storage;
    const int t=blockIdx.x, lane=threadIdx.x, n=*count;
    const float inv=1.f/params[t].temperature;
    SparseKey carry=0;
    // Keep every tie ordered by absolute token id, regardless of atomic insertion order.
    // 32 retained entries + 992 new entries, including the final partial tile.
    for(int start=0;start<n;start+=992){
        SparseKey keys[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            int p=j*256+lane-32, i=start+p;
            SparseKey key=p<0 ? carry : 0;
            if(p>=0 && i<n && (masks[i] & (1u<<t))){
                int id=ids[i];
                key=(SparseKey(fkey(rb(lg[t*width+id])*inv))<<32) | unsigned(~(base+id));
            }
            keys[j]=key;
        }
        Sort(storage).SortDescendingBlockedToStriped(keys);
        carry=keys[0];
        __syncthreads();
    }
    if(lane<32){
        unsigned k=unsigned(carry>>32);
        pairs[64*t+2*lane]=carry ? __uint_as_float((k&0x80000000u) ? k^0x80000000u : ~k) : -INFINITY;
        pairs[64*t+2*lane+1]=float(carry ? int(~unsigned(carry)) : VOCAB+base+lane);
    }
}
__global__ void sparse_pick(const float* pairs, int T, const SampleParams* params,
    const int* draft, const int* rowpos, int* out, const int* qn,const int* qtok,const float* qp,int gumbel) {
    const int t=blockIdx.x;
    const SampleParams sp=params[t];
    if(sp.temperature<=0.f)return;
    const int lane=threadIdx.x;
    __shared__ float vals[QC];
    __shared__ int cidx[QC];
    const int peer=lane/32;
    const float* p=pairs+((peer*T+t)*QC+lane%32)*2;
    const float* other=pairs+((1-peer)*T+t)*QC*2;
    const unsigned key=fkey(p[0]);
    int pos=lane%32;
    #pragma unroll
    for(int j=0;j<QC;j++){
        unsigned k=fkey(other[j*2]);
        pos+=k>key || (k==key && other[j*2+1]<p[1]);
    }
    if(pos<QC){ vals[pos]=p[0]; cidx[pos]=int(p[1]); }
    __syncthreads();
    if(lane!=0)return;
    const int d=draft[t], ncand=sp.top_k;
    const float mx=vals[0],Zall=0.f;
    curandStatePhilox4_32_10_t rng;
    curand_init(sp.seed,(unsigned long long)rowpos[t],0,&rng);
    const float u_acc=curand_uniform(&rng),u_smp=curand_uniform(&rng);
    // thread 0: weights of the sorted candidates, top-p cut, then accept / sample (fixed order)
    const int n = ncand;
    float Zc = 0.f;
    for (int j = 0; j < n; j++) Zc += __expf(vals[j] - mx);
    const float Zref = sp.top_k <= 0 ? Zall : Zc;   // top-p is relative to the distribution after top-k
    int kept = n;
    if (sp.top_p < 1.f) {
        float a = 0.f, target = sp.top_p * Zref;
        for (int j = 0; j < n; j++) { a += __expf(vals[j] - mx); if (a >= target) { kept = j + 1; break; } }
    }
    float Zk = 0.f, pd = 0.f;
    for (int j = 0; j < kept; j++) { float w = __expf(vals[j] - mx); Zk += w; if (cidx[j] == d) pd = w; }
    if (d >= 0) {
        atomicAdd(&g_sstat[0], pd / Zk); atomicAdd(&g_sstat[1], __expf(vals[0] - mx) / Zk); atomicAdd(&g_sstat[2], 1.f);
        if (cidx[0] == d) atomicAdd(&g_sstat[3], 1.f);
    }
    const int nq = (qn && d >= 0) ? qn[t] : 0;
    if (nq > 0) {  // sampled draft: accept with probability min(1, p(d)/q(d)), else sample max(p - q, 0)
        const int* qt = qtok + (size_t)t * QC; const float* qv = qp + (size_t)t * QC;
        auto qof = [&](int tok) { for (int k = 0; k < nq; k++) if (qt[k] == tok) return qv[k]; return 0.f; };
        const float qd = qof(d);
        if (u_acc * qd * Zk < pd) { out[2 * t] = d; out[2 * t + 1] = 1; return; }
        float R = 0.f;
        for (int j = 0; j < kept; j++) R += fmaxf(__expf(vals[j] - mx) / Zk - qof(cidx[j]), 0.f);
        float target = u_smp * R, a = 0.f;
        int pick = -1, last = -1;
        for (int j = 0; j < kept; j++) {
            float r = fmaxf(__expf(vals[j] - mx) / Zk - qof(cidx[j]), 0.f);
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
            const double sc = (double)(vals[j] - mx) + gumbel_noise(sp.seed, (unsigned)rowpos[t], (unsigned)i);   // log p_i + g_i up to a constant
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
        float w = __expf(vals[j] - mx);
        if (a + w > target) { pick = cidx[j]; break; }
        a += w;
    }
    if (pick < 0) pick = cidx[kept - 1];   // rounding at the end of the walk
    out[2 * t] = pick; out[2 * t + 1] = pick == d ? 1 : 0;
}
