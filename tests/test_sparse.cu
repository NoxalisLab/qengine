#define main engine_main14
#include "engine.cu"
#undef main
template<typename T> T* managed14(int n) { T* p; CK(cudaMallocManaged(&p,n*sizeof(T))); return p; }
int main(int argc,char** argv){
    if(argc!=2 || strcmp(argv[1],"--check-sparse")) return engine_main14(argc,argv);
    constexpr int R=5, V=VOCAB/2;
    float *scores=managed14<float>(VOCAB*R), *pairs=managed14<float>(128*R);
    int *idx=managed14<int>(V), *cnt=managed14<int>(2), *d=managed14<int>(R), *pos=managed14<int>(R);
    unsigned *m=managed14<unsigned>(V);
    auto params=managed14<SampleParams>(R);
    int *ref=managed14<int>(2*R), *got=managed14<int>(2*R);
    int checked=0;
    for(int n:{33,95,991,992,993,2111,V}) for(int kind=0;kind<3;kind++){
        std::fill(scores,scores+VOCAB*R,-INFINITY);
        cnt[0]=n; cnt[1]=kind==2?0:n;
        for(int i=0;i<n;++i){
            int id=V-1-i;
            idx[i]=id;
            m[i]=i<32 ? 31u : 1u<<(i%R);
            for(int t=0;t<R;t++) if(m[i]&(1u<<t)){
                for(int rank=0;rank<2;rank++) if(i<cnt[rank]){
                    float v=kind==0 ? 1.f : float(int((id*3571u+rank*73u+t)%997)-500)/91.f;
                    scores[(rank*R+t)*V+id]=v;
                }
            }
        }
        for(int rep=0;rep<12;rep++){
            for(int t=0;t<R;t++){
                params[t]=SampleParams{rep%2?.6f:1.f, t==0?2:t==1?20:32,rep%3?.95f:1.f,unsigned(1234+rep)};
                pos[t]=t+213; d[t]=t%2?0:V-1;
            }
            for(int rank=0;rank<2;rank++) sparse32<<<R,256>>>(scores+rank*R*V,V,rank*V,params,idx,m,cnt+rank,pairs+rank*64*R);
            k_sample<<<R,1024>>>(scores,R,V,SampleParams{},d,pos,ref,params,nullptr,nullptr,nullptr,rep%2);
            sparse_pick<<<R,64>>>(pairs,R,params,d,pos,got,nullptr,nullptr,nullptr,rep%2);
            CK(cudaDeviceSynchronize());
            for(int t=0;t<2*R;t++) if(ref[t]!=got[t]){
                fprintf(stderr,"mismatch n=%d kind=%d rep=%d t=%d ref=%d got=%d\n",n,kind,rep,t,ref[t],got[t]);return 2;
            }
            checked+=R;
        }
    }
    printf("Sparse parity OK %d rows\n",checked);
    return 0;
}
