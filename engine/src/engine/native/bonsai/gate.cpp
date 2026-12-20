// SPDX-License-Identifier: AGPL-3.0-only
// One gate slice. Compare identical real Q2_0 and Q8_0 blocks.
#include <arm_neon.h>
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan.h>
#include "triad_spv.h"
extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void g1w8_rocket_i8_weights_free(void*,void*);
size_t g1w8_rocket_i8_weights_bytes(const void*);
void* g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
void g1w8_ledger(uint64_t*);
int ink_planes(void*,int,const int8_t*,int32_t*,void*,int);
int ink_fit(int,int);
}
namespace {
using Clock=std::chrono::steady_clock;
void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
#include "integer_queue.inc"
constexpr int M=64,N=2304,B=64,K=4096;
struct W {__fp16 d; uint8_t q[16];};
struct X {__fp16 d; int8_t q[32];};
static_assert(sizeof(W)==18 && sizeof(X)==34);
template<class T> void load(const std::string &name,std::vector<T> &v){
    std::ifstream f(name,std::ios::binary);
    require(f.read((char*)v.data(),v.size()*sizeof(T)) && f.peek()==EOF,"fixture");
}
std::vector<W> weights(N*B),panels(N*B);
std::vector<X> input(M*2*B);
std::vector<float> out(M*N),ref(M*N);
std::vector<float32x4_t> carry(M*N);
int block;
int value(const W &w,int k){return ((w.q[k/4]>>(2*(k%4)))&3)-1;}
void cpu(){
#pragma omp parallel for num_threads(4) schedule(static)
    for(int j=0;j<N;j++)for(int i=0;i<M;i+=4){
        float32x4_t sum[4]{};
        for(int b=0;b<B;b++){
            const W &w=panels[j*B+b];
            uint8x16_t v=vld1q_u8(w.q), mask=vdupq_n_u8(3);
            int8x16_t one=vdupq_n_s8(1);
            for(int h=0;h<2;h++){
                auto lo=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v,mask)),one);
                auto hi=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v,2),mask)),one);
                v=vshrq_n_u8(v,4);
                for(int r=0;r<4;r++){
                    auto &x=input[((i+r)*B+b)*2+h];
                    int32x4_t d{};
                    d=vdotq_s32(vdotq_s32(d,lo,vld1q_s8(x.q)),hi,vld1q_s8(x.q+16));
                    sum[r]=vmlaq_n_f32(sum[r],vcvtq_f32_s32(d),float(w.d)*float(x.d));
                }
            }
        }
        for(int r=0;r<4;r++)out[(i+r)*N+j]=vaddvq_f32(sum[r]);
    }
}
}
#if defined(BONSAI_MEMORY) || defined(BONSAI_LANES)
static __attribute__((noinline)) void reduce_gate(int first,int count,const int32_t *p,
                                                  float32x4_t *carry,float *out){
#else
extern "C" void ink_reduce(int,int first,int count,const int32_t *p){
#endif
    if(count!=8)std::abort();
    for(int j=0;j<768;j+=4)for(int i=0;i<M;i++){
        auto pos=i*N+first+j;
        auto w=&weights[(first+j)*B+block];
        float32x4_t scale={float(w[0].d),float(w[B].d),float(w[2*B].d),float(w[3*B].d)};
        for(int h=0;h<2;h++){
            auto a=p+(4*h*768+j)*M+4*i;
            int32x4x4_t rows;
            for(int l=0;l<4;l++)rows.val[l]=vld1q_s32(a+l*768*M);
            int32_t dots[16];vst4q_s32(dots,rows);
            float d=float(input[2*(i*B+block)+h].d);
            for(int r=0;r<4;r++){
                auto s=(!block&&!h)?vdupq_n_f32(0):carry[pos+r];
                s=vmlaq_n_f32(s,vcvtq_f32_s32(vld1q_s32(dots+4*r)),scale[r]*d);
                carry[pos+r]=s;
                if(block==B-1 && h)out[pos+r]=vaddvq_f32(s);
            }
        }
    }
}
#ifdef BONSAI_MEMORY
#include "memory.inc"
#elif defined(BONSAI_LANES)
#include "lanes.inc"
#ifdef BONSAI_CHAIN
#include "chain.inc"
#endif
#endif
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live||std::string(argv[1])=="host","mode");
    require(!setenv("ROCKET_MM_NT","768",1)&&ink_fit(8,32),"plan");
    std::string root=std::string(argv[2])+"/";
    load(root+"gate.q2",weights);
    auto start=Clock::now();
    for(int j=0;j<N*B;j++){
        panels[j].d=weights[j].d;
        for(int k=0;k<16;k++){
            unsigned v=0;
            for(int t=0;t<4;t++)v|=(1+value(weights[j],k+16*t))<<(2*t);
            panels[j].q[k]=v;
        }
    }
    std::cout<<"cpu_setup "<<ms(start)<<" "<<sizeof(W)*panels.size()<<std::endl;
    IntegerQueue gpu(M,N,2*B,1);
    auto g=(int32_t*)gpu.ptr[1];
    start=Clock::now();
    for(int j=0;j<N;j++)for(int b=0;b<B;b++){
        auto &w=weights[j*B+b];
        for(int t=0;t<4;t++)memcpy(g+(5*b+t)*N+j,w.q+4*t,4);
        float scale=w.d;memcpy(g+(5*b+4)*N+j,&scale,4);
    }
    std::cout<<"gpu_setup "<<ms(start)<<" "<<5*B*N*4<<std::endl;
    std::array<void*,B> packs{};
    std::vector<int8_t> bank(B*N*256),x(M*256);
    std::vector<int32_t> temp(8*768*M);
    start=Clock::now();
    void *ctx=live?g1w8_rocket_i8_ctx_create(3):nullptr;
    require(!live||ctx,"context");
    size_t bytes=0;
    for(int b=0;b<B;b++){
        int8_t *base=bank.data()+b*N*256;
        for(int j=0;j<N;j++)for(int k=0;k<64;k++)
            base[j*256+(k/32*4+(k/4)%4)*32+k%32]=value(weights[j*B+b],k);
        if(live){
            packs[b]=g1w8_rocket_i8_weights_pack_gw(ctx,M,256,N,base,32);
            require(packs[b],"pack");
            bytes+=g1w8_rocket_i8_weights_bytes(packs[b]);
        }
    }
    if(live)std::vector<int8_t>().swap(bank);
    std::cout<<"npu_setup "<<ms(start)<<" "<<bytes<<std::endl;
    for(int text=0;text<2;text++){
        load(root+(text?"queue.q8":"porto.q8"),input);
        ggml_cpu_init();
        const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q2_0)->vec_dot;
#pragma omp parallel for num_threads(4)
        for(int i=0;i<M;i++)for(int j=0;j<N;j++)
            dot(K,&ref[i*N+j],0,weights.data()+j*B,0,input.data()+i*2*B,0,1);
#ifdef BONSAI_MEMORY
        for(int r=0;r<(live?5:1);r++)for(char m:std::string((r+text)%2?"ECWRVA":"AVRWCE")){
            mode=m;
            reverse_order=(r+text)%2;
            if(m=='W'||m=='E')std::fill(second.begin(),second.end(),NAN);
#elif defined(BONSAI_CHAIN)
        for(int r=0;r<(live?5:1);r++)for(char m:std::string((r+text)%2?"HGhgA":"AghGH")){
            mode='t';
            chain_enabled=m=='h'||m=='H';
            chain_profile=m=='G'||m=='H';
            uint64_t base[2];
            g1w8_ledger(base);
            Irqs before{};
            if(live && m!='A')before=read_irqs();
#elif defined(BONSAI_LANES)
        for(int r=0;r<(live?5:1);r++)for(char m:std::string((r+text)%2?"tlrTLRVA":"AVRLTrlt")){
            mode=m;
#else
        for(int r=0;r<(live?5:1);r++)for(char m:std::string(r%2?"RVA":"AVR")){
#endif
            std::fill(out.begin(),out.end(),NAN);
            start=Clock::now();
            if(m=='A')cpu();
            if(m=='V'){
                auto a=(int32_t*)gpu.ptr[0];
                for(int u=0;u<M*2*B;u++){
                    memcpy(a+9*u,input[u].q,32);
                    float d=input[u].d;memcpy(a+9*u+8,&d,4);
                }
                gpu.dispatch(start);
                memcpy(out.data(),gpu.ptr[2],out.size()*4);
            }
            if(m!='A'&&m!='V')for(block=0;block<B;block++){
                for(int i=0;i<M;i++)for(int u=0;u<8;u++)
                    memcpy(x.data()+(i*8+u)*32,input[(i*B+block)*2+u/4].q,32);
                if(live)require(!ink_planes(ctx,8,x.data(),temp.data(),packs[block],1),"Rocket");
                else for(int first=0;first<N;first+=768){
#pragma omp parallel for num_threads(4)
                    for(int u=0;u<8;u++)for(int j=0;j<768;j++)for(int i=0;i<M;i++){
                        auto w=bank.data()+(block*N+first+j)*256+u*32;
                        auto a=x.data()+(i*8+u)*32;
                        int32x4_t d{};
                        for(int k=0;k<32;k+=16)d=vdotq_s32(d,vld1q_s8(w+k),vld1q_s8(a+k));
                        temp[(u*768+j/4*4)*M+4*i+j%4]=vaddvq_s32(d);
                    }
                    ink_reduce(0,first,8,temp.data());
                }
            }
            double elapsed=ms(start);
#ifdef BONSAI_MEMORY
            if(m=='W'||m=='E'){
                require(!memcmp(second.data(),ref.data(),M*N*sizeof(float)),"RAM identity");
                report(text,r);
            }
#elif defined(BONSAI_CHAIN)
            if(live && m!='A')chain_report(text,r,m,before,base);
#elif defined(BONSAI_LANES)
            if(m=='R'||m=='L'||m=='T'){
                std::cout<<"lanes "<<text<<" "<<r<<" "<<m;
                for(auto &a:timers){
                    std::cout<<" "<<a.wall<<" "<<a.cpu;
                    a={};
                }
                std::cout<<std::endl;
            }
#endif
            int bad=0;
            for(size_t j=0;j<out.size();j++)if(!std::isfinite(out[j])||memcmp(&out[j],&ref[j],4))bad++;
            std::cout<<"compare "<<text<<" "<<r<<" "<<m<<" "<<elapsed<<" "<<bad<<std::endl;
            require(!bad,"identity");
        }
    }
    if(ctx){
        for(auto p:packs)g1w8_rocket_i8_weights_free(ctx,p);
        g1w8_rocket_i8_ctx_free(ctx);
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
#if defined(BONSAI_MEMORY) || defined(BONSAI_CHAIN)
    constexpr int paths=4;
#elif defined(BONSAI_LANES)
    constexpr int paths=6;
#else
    constexpr int paths=1;
#endif
    require(counts[0]==(live?1920*paths:0)&&counts[1]==(live?15360*paths:0),"ledger");
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
