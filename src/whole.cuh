// Round-robin distinct expert IDs. Every active pair keeps its original slot.
__global__ void k_place8(const int* ids,int rank,int* g,int T) {
    KT_SCOPE();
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
__global__ void k_act8(const bf16* z,bf16* a,const int* g) {
    KT_SCOPE();
    int p=blockIdx.x;
    if(g[620+p]<0)return;
    for(int j=threadIdx.x;j<512;j+=256) {
        const bf16* x=z+p*1024+j;
        a[p*512+j]=f2b(siluf_(b2f(x[0]))*b2f(x[512]));
    }
}
__global__ void k_pack8(const float* y,bf16* out,const int* g,int T) {
    KT_SCOPE();
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=g[620+i/H]>=0 ? f2b(y[i]) : f2b(0.f);
    if(i<8) out[T*8*H+i]=f2b(0.f);
}
__global__ void k_unpack8(const float* ex,const float* w,float* out,int T) {
    KT_SCOPE();
    int i=blockIdx.x*256+threadIdx.x, t=i/H, j=i%H;
    auto y=(const bf16*)(ex+T*H);
    float a=0,b=0;
    #pragma unroll
    for (int k=0;k<4;k++){
        a+=w[8*t+k]*b2f(y[(8*t+k)*H+j]);
        b+=w[8*t+4+k]*b2f(y[(8*t+4+k)*H+j]);
    }
    out[2*t*H+j]=a+b;
    out[2*t*H+H+j]=ex[i];
}

template<bool UP, bool FAST>
__global__ void __launch_bounds__(256) k_gemv8(PW W, const bf16* x, const int* g, void* dest) {
    KT_SCOPE();
    constexpr int IN = UP ? H : 512, OUT = UP ? 1024 : H;
    int group = blockIdx.x / (OUT/8);
    if (group >= g[0]) return;
    int col = (blockIdx.x % (OUT/8))*8+(threadIdx.x>>5);
    int row = g[1+group]*OUT+col, n = g[513+group], p = 769+8*group;
    int lane=threadIdx.x & 31;
    int slots[8], inputs[8];
    float sum[8];
    if (FAST && n==1) {
        slots[0]=g[p];
        inputs[0]=UP ? g[620+(slots[0])] : slots[0];
        moe_group_rows<IN>(W,row,x,IN,inputs,1,lane,sum,1);
        if (!lane) {
            if (UP) ((bf16*)dest)[slots[0]*OUT+col]=f2b(sum[0]);
            else ((float*)dest)[slots[0]*OUT+col]=sum[0];
        }
        return;
    }
    #pragma unroll
    for (int j=0;j<5;j++) {
        slots[j]=j<n ? g[p+j] : 0;
        inputs[j]=UP ? g[620+(slots[j])] : slots[j];
    }
    moe_group_rows<IN>(W,row,x,IN,inputs,n,lane,sum,min(n,5));
    if (!lane) {
        #pragma unroll
        for (int j=0;j<5;j++) if (j<n) {
            if (UP) ((bf16*)dest)[slots[j]*OUT+col]=f2b(sum[j]);
            else ((float*)dest)[slots[j]*OUT+col]=sum[j];
        }
    }
}
