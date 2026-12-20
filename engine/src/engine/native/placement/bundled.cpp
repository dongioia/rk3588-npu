// SPDX-License-Identifier: AGPL-3.0-only
// Fixed Inkling gate/up fixture. One caller owns all provider contexts.
#define main same_main
#include "same.cpp"
#undef main
extern "C" {
void *g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
int ink_plan(int);
int ink_planes(void*,int,const int8_t*,int32_t*,void*,int);
}
namespace {
Projection *active;
int start_group;
struct Bundle {
    int count;
    Device dev;
    std::vector<int8_t> x;
    Bundle(int n,Projection &a,bool live):count(n),x(n*P*width){
        if(!live)return;
        dev.ctx=g1w8_rocket_i8_ctx_create(3);
        require(dev.ctx,"group context");
        std::vector<int8_t> w(n*H*width);
        for(int g=0;g<groups;g+=n){
            for(int j=0;j<H;j++)for(int u=0;u<n;u++)
                memcpy(w.data()+(j*n+u)*width,&a.t.w[((g+u)*H+j)*width],width);
            dev.packs[g]=g1w8_rocket_i8_weights_pack_gw(dev.ctx,P,n*width,H,w.data(),width);
            require(dev.packs[g],"group bank");
        }
    }
};
}
#ifdef INK_ACCUMULATE
#include "accumulate.inc"
#endif
extern "C" void ink_reduce(int,int first,int count,const int32_t *src){
    auto &a=*active;
#ifdef INK_ACCUMULATE
    if(count!=8 && count!=24)return reduce_digits(a,first,count,src);
#endif
    // Keep a stripe of four output channels in each vector. The native
    // cube has four adjacent lanes at each row, with P rows per stripe.
    for(int j=first;j<first+768;j+=4){
        for(int i=0;i<M;i++){
            int pos=i*H+j;
            auto sum=start_group?vld1q_f32(&a.result[pos]):vdupq_n_f32(0);
            for(int u=0;u<count;u+=8){
                int g=start_group+u;
                auto even=vdupq_n_f32(0),odd=even;
                for(int k=0;k<8;k+=2){
                    auto v=src+((u+k)*768+j-first)*P+4*i;
                    auto s=&a.scales[(g+k)*H+j];
                    even=vfmaq_f32(even,vcvtq_f32_s32(vld1q_s32(v)),vld1q_f32(s));
                    odd=vfmaq_f32(odd,vcvtq_f32_s32(vld1q_s32(v+768*P)),vld1q_f32(s+H));
                }
                auto d=vmulq_n_f32(vld1q_f32(&a.block[g/8*H+j]),a.t.act[i*groups+g]);
                sum=vfmaq_f32(sum,vaddq_f32(even,odd),d);
            }
            if(start_group+count==groups)sum=vmulq_n_f32(vmulq_n_f32(sum,0.5f),a.ref.factor);
            vst1q_f32(&a.result[pos],sum);
        }
    }
}
#ifndef INK_CONCURRENT
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live || std::string(argv[1])=="host","backend");
    // As in the lxask group provider, fit one complete worker slice.
    // The provider checks CBUF fit. Verify its actual plan before opening Rocket.
    require(!setenv("ROCKET_MM_NT","768",1),"slice width");
    require(ink_plan(8) && ink_plan(24),"unexpected group tiling");
#ifdef INK_ACCUMULATE
    for(int count:{2,6,18})require(ink_fit(count,256),"K256 plan");
#endif
    ggml_cpu_init();
    Reference n(false,(std::string(argv[2])+"/npu.routed").c_str(),109);
    auto check=[&](const float *y){require(!memcmp(y,n.expected.data(),n.expected.size()*4),"oracle");};
    check(n.run());
    Gate clock_probe(n);
    Projection a(n,false,live);
    a.pack_cpu();
    active=&a;
    Bundle eight(8,a,live);
#ifdef INK_ACCUMULATE
    Fold single(1,a,live),triple(3,a,live),all(9,a,live);
    constexpr uint64_t submissions=858,tasks=4914;
    const char *order[]={"ABDSL","LSDBA"};
#else
    Bundle large(24,a,live);
    constexpr uint64_t submissions=3627,tasks=11232;
    const char *order[]={"ARGBT","TBGRA"};
#endif
    std::vector<int32_t> part(plane*8),cube(live?0:plane*24);
    auto grouped=[&](Bundle &b,bool native){
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<M;i++)a.t.activation((float*)n.x->data+i*H,i);
        int size=b.count;
        for(int g=0;g<groups;g+=size){
            start_group=g;
            for(int i=0;i<P;i++)for(int u=0;u<size;u++)
                memcpy(b.x.data()+(i*size+u)*width,&a.t.a[((g+u)*P+i)*width],width);
            if(live){
                require(!ink_planes(b.dev.ctx,size,b.x.data(),part.data(),b.dev.packs[g],native),"bundle");
            }else{
#pragma omp parallel for num_threads(3)
                for(int r=0;r<3;r++){
                    auto dst=cube.data()+r*size*768*P;
                    for(int u=0;u<size;u++)for(int j=0;j<768;j++)for(int i=0;i<M;i++){
                        auto w=&a.t.w[((g+u)*H+r*768+j)*width];
                        auto x=&b.x[(i*size+u)*width];
                        auto dot=vdotq_s32(vdupq_n_s32(0),vld1q_s8(w),vld1q_s8(x));
                        int32_t v=vaddvq_s32(vdotq_s32(dot,vld1q_s8(w+16),vld1q_s8(x+16)));
                        if(native)dst[(u*768+j/4*4)*P+4*i+j%4]=v;
                        else part[u*plane+i*H+r*768+j]=v;
                    }
                    if(native)ink_reduce(r,r*768,size,dst);
                }
            }
            if(!native)a.consume(part.data(),g);
        }
        return a.result.data();
    };
    for(int round=0;round<(live?13:2);round++){
        for(char m:std::string(order[round%2])){
            std::fill(a.result.begin(),a.result.end(),NAN);
            auto t=Clock::now();
            const float *out=m=='A'?a.run(false,true,nullptr,true):
#ifdef INK_ACCUMULATE
                m=='B'?grouped(eight,true):(m=='D'?single:m=='S'?triple:all).run(a,live,part.data());
#else
                m=='R'?a.run(live,true,part.data(),false):grouped(m=='T'?large:eight,m!='G');
#endif
            double elapsed=ms(t);
            check(out);
            std::cout<<"match "<<round<<" "<<m<<" "<<elapsed<<std::endl;
        }
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    require(counts[0]==(live?submissions:0) && counts[1]==(live?tasks:0),"ledger");
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
#endif
