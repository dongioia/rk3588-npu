// SPDX-License-Identifier: AGPL-3.0-only
// GGML ARM Q8_0 single-row reduction, see NOTICE.
#define INKLING_ADAPTIVE
#include "graph.cpp"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
#include <iostream>
#include <fstream>
#include <future>
#include <sched.h>
extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void* g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
void g1w8_rocket_i8_weights_free(void*,void*);
int g1w8_planes(void*,const int8_t*,int32_t*,void*);
void g1w8_ledger(uint64_t*);
}
namespace {
#include "mali.inc"
constexpr int G=72,N=1024,P=1152,A=3072;
void affinity(){
    cpu_set_t set;
    require(sched_getaffinity(0,sizeof(set),&set)==0,"affinity");
    for(int i=0;i<CPU_SETSIZE;i++)require(!CPU_ISSET(i,&set)||(i>=4&&i<=7),"A76 only");
}
struct Rocket {
    void *ctx=nullptr,*weights=nullptr;
    std::vector<int8_t> x=std::vector<int8_t>(4*H);
    std::vector<int32_t> raw=std::vector<int32_t>(4*P*G);
    Vec scales=Vec(N*G);
    Rocket(bool live,const block_q8_0 *w){
        std::vector<int8_t> b(P*H);
        for(int j=0;j<N;j++)for(int g=0;g<G;g++){
            memcpy(&b[j*H+32*g],w[j*G+g].qs,32);
            scales[j*G+g]=ggml_fp16_to_fp32(w[j*G+g].d);
        }
        if(live){
            ctx=g1w8_rocket_i8_ctx_create(3);require(ctx,"ctx");
            weights=g1w8_rocket_i8_weights_pack_gw(ctx,4,H,P,b.data(),32);
            require(weights,"weights");
        }
    }
    ~Rocket(){
        if(weights)g1w8_rocket_i8_weights_free(ctx,weights);
        if(ctx)g1w8_rocket_i8_ctx_free(ctx);
    }
    void run(const block_q8_0 *q,const block_q8_0 *w,float *out){
        affinity();
        float d[G];
        for(int g=0;g<G;g++){
            d[g]=ggml_fp16_to_fp32(q[g].d);
            for(int k=0;k<32;k++)x[(k/4%4)*H+32*g+k]=q[g].qs[k];
        }
        if(ctx)require(!g1w8_planes(ctx,x.data(),raw.data(),weights),"planes");
        else for(int g=0;g<G;g++)for(int j=0;j<N;j++){
            auto a=q[g].qs,b=w[j*G+g].qs;
            auto p=vdotq_s32(vdupq_n_s32(0),vld1q_s8(a),vld1q_s8(b));
            p=vdotq_s32(p,vld1q_s8(a+16),vld1q_s8(b+16));
            for(int l=0;l<4;l++)raw[(4*g+l)*P+j]=p[l];
        }
        for(int j=0;j<N;j++){
            float32x4_t acc[2]{};
            for(int g=0;g<G;g++){
                auto v=raw.data()+4*g*P+j;
                int32x4_t lanes{v[0],v[P],v[2*P],v[3*P]};
                acc[g%2]=vmlaq_n_f32(acc[g%2],vcvtq_f32_s32(lanes),d[g]*scales[j*G+g]);
            }
            out[j]=vaddvq_f32(acc[0])+vaddvq_f32(acc[1]);
        }
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live||std::string(argv[1])=="host","mode");
    affinity();
    ggml_cpu_init();
    std::ifstream in(argv[2],std::ios::binary);
    std::ofstream out(argv[3],std::ios::binary);
    std::vector<block_q8_0> w((A+2*N)*G),q(G);
    Vec x(96*H),y(A+2*N),ref(A+2*N);
    require(bool(in.read((char*)w.data(),w.size()*sizeof(block_q8_0)).read((char*)x.data(),x.size()*4))
            && in.peek()==EOF,"fixture");
    auto tr=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    auto start=Clock::now();
    IntegerQueue gpu(1,A,G,1);
    for(int j=0;j<A;j++)pack(&w[j*G],gpu.ptr[1],A,j);
    Rocket rocket(live,&w[(A+N)*G]);
    std::cout<<"setup "<<ms(start)<<std::endl;
    double cpu=0,mixed=0;
    for(int r=0;r<96;r++){
        tr->from_float(x.data()+r*H,q.data(),H);
        auto baseline=[&]{
            auto t=Clock::now();
            #pragma omp parallel for num_threads(4)
            for(int j=0;j<A+2*N;j++)
                tr->vec_dot(H,&ref[j],0,&w[j*G],0,q.data(),0,1);
            cpu+=ms(t);
        };
        auto devices=[&]{
            auto t=Clock::now();
            pack(q.data(),gpu.ptr[0],1,0);
            static_cast<int32_t*>(gpu.ptr[0])[648]=0;
            gpu.submit_work();
            auto result=std::async(std::launch::async,[&]{
                rocket.run(q.data(),&w[(A+N)*G],&y[A+N]);
            });
            for(int j=A;j<A+N;j++)
                tr->vec_dot(H,&y[j],0,&w[j*G],0,q.data(),0,1);
            gpu.finish_work();
            memcpy(y.data(),gpu.ptr[2],A*4);
            result.get();
            mixed+=ms(t);
        };
        if(r%2){devices();baseline();}else{baseline();devices();}
        require(!memcmp(ref.data(),y.data(),y.size()*4),"projection mismatch");
        out.write((char*)y.data(),y.size()*4);
    }
    out.close();require(out.good(),"output");
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    std::cout<<"mean_ms "<<cpu/96<<" "<<mixed/96<<std::endl;
    std::cout<<"jobs "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
