// Single-stream draft only. A second-best tie has zero margin.
struct DraftPair14 {
    float hi, lo;
    int id;
    __device__ void offer(float v, int i) {
        if (v>hi || (v==hi && i<id)) {lo=hi; hi=v; id=i;}
        else lo=fmaxf(lo,v);
    }
};
__global__ void depth_local14(const float* lg,int n,int base,DraftPair14* partial) {
    DraftPair14 pair={-INFINITY,-INFINITY,2147483647};
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) pair.offer(rb(lg[i]),base+i);
    __shared__ DraftPair14 p[256];
    int i=threadIdx.x;
    p[i]=pair;
    __syncthreads();
    for(int w=128;w;w>>=1){
        if(i<w){
            auto b=p[i+w];
            p[i].offer(b.hi,b.id);
            p[i].lo=fmaxf(p[i].lo,b.lo);
        }
        __syncthreads();
    }
    if(!i) partial[blockIdx.x]=p[0];
}
__global__ void depth_finish14(const DraftPair14* partial, float* out,
                                unsigned long long seed,int position) {
    __shared__ DraftPair14 p[64];
    int i=threadIdx.x;
    p[i]=partial[i];
    __syncthreads();
    for(int w=32;w;w>>=1){
        if(i<w){
            auto b=p[i+w];
            p[i].offer(b.hi,b.id);
            p[i].lo=fmaxf(p[i].lo,b.lo);
        }
        __syncthreads();
    }
    if(!i){
        // Independent local Philox state. The target draw and its order stay unchanged.
        curandStatePhilox4_32_10_t rng;
        curand_init(seed,(unsigned long long)position,0,&rng);
        (void)curand_uniform(&rng);
        out[0]=p[0].hi; out[1]=float(p[0].id); out[2]=p[0].lo; out[3]=curand_uniform(&rng);
    }
}
// QE_DEPTH_GATE=1 (default on since 14/12/2026, 0 turns it off; Codex depth14 mode 6): solo sampled K=4 requests draft further only while the
// latest MTP top1-top2 gap is >= 2.5; 2: draw-aware threshold (mode 7). The target computation is unchanged.
static int depth_mode14=(getenv("QE_DEPTH_GATE") ? atoi(getenv("QE_DEPTH_GATE")) : 1)==2 ? 7 : (getenv("QE_DEPTH_GATE") ? atoi(getenv("QE_DEPTH_GATE")) : 1) ? 6 : 0;
// QE_DEPTH_THR: mode 6 threshold on the MTP top1-top2 logit gap (default 2.5). Drafts never change a seeded output.
static float depth_thr14=getenv("QE_DEPTH_THR") ? (float)atof(getenv("QE_DEPTH_THR")) : 2.5f;
static int depth_pick14(Scratch& s,const SampleParams& sp,int pos,int depth,
                        bool& extend,cudaStream_t st) {
    static DraftPair14* partial=nullptr;
    if(!partial) CK(cudaMalloc(&partial,64*sizeof(DraftPair14)));
    depth_local14<<<64,256,0,st>>>(s.logits,VL(),g_rank*VL(),partial);
    depth_finish14<<<1,64,0,st>>>(partial,s.amax,sp.seed,pos);
    NC(ncclAllGather(s.amax,s.gmax,4,ncclFloat,g_comm,st));
    float h[8];
    CK(cudaMemcpyAsync(h,s.gmax,sizeof(h),cudaMemcpyDeviceToHost,st));
    CK(cudaStreamSynchronize(st));
    int a=(h[4]>h[0] || (h[4]==h[0] && h[5]<h[1]))?4:0;
    float gap=h[a]-std::max(h[a+2],h[4-a]);
    float threshold=depth_thr14;
    if(depth_mode14==7) threshold=1.5f+2.f*h[3]+0.5f*depth;
    extend=gap>=threshold;
    return int(h[a+1]);
}
