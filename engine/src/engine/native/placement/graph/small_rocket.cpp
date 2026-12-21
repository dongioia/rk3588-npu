// SPDX-License-Identifier: AGPL-3.0-only
// Q8_0 lane layout follows GGML ARM and the Inkling value projection.
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <vector>
#include <fstream>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstdlib>
extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void* g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
void g1w8_rocket_i8_weights_free(void*,void*);
int g1w8_planes(void*,const int8_t*,int32_t*,void*,int);
void g1w8_ledger(uint64_t*);
}
static void check(bool v){if(!v){puts("STOP");std::exit(1);}}
static long ns(clockid_t id=CLOCK_MONOTONIC){
    timespec t{};check(!clock_gettime(id,&t));return t.tv_sec*1000000000L+t.tv_nsec;
}
int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    check(argc==3);
    bool live=!strcmp(argv[1],"rocket");
    check(live || !strcmp(argv[1],"host"));
    ggml_cpu_init();
    constexpr int n=1152;
    auto tr=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    for(int k:{576,960,896}){
        int g=k/32;
        std::ifstream in(std::string(argv[2])+"/"+std::to_string(k)+".bin",std::ios::binary);
        std::vector<block_q8_0> w(n*g),q(g);
        std::vector<int8_t> weights(n*k),mask(4*k);
        std::vector<int32_t> raw(4*g*n),truth(4*g*n);
        std::vector<float> x(k),ref(n),v(n),scales(n*g),a(g);
        void *ctx=nullptr,*bank=nullptr;
        for(int t=0;t<2;t++){
            check(bool(in.read((char*)x.data(),k*4)));
            auto last=w;
            check(bool(in.read((char*)w.data(),w.size()*sizeof(w[0]))));
            if(t)check(!memcmp(last.data(),w.data(),w.size()*sizeof(w[0])));
            printf("enter %d %d\n",k,t);
            tr->from_float(x.data(),q.data(),k);
            for(int j=0;j<n;j++){
                tr->vec_dot(k,&ref[j],0,&w[j*g],0,q.data(),0,1);
                check(std::isfinite(ref[j]));
                for(int b=0;b<g;b++){
                    auto &p=w[j*g+b];
                    memcpy(&weights[j*k+b*32],p.qs,32);
                    scales[j*g+b]=ggml_fp16_to_fp32(p.d);
                    auto z=vdotq_s32(vdupq_n_s32(0),vld1q_s8(q[b].qs),vld1q_s8(p.qs));
                    z=vdotq_s32(z,vld1q_s8(q[b].qs+16),vld1q_s8(p.qs+16));
                    for(int l=0;l<4;l++)truth[(b*4+l)*n+j]=z[l];
                }
            }
            if(live && !t){
                ctx=g1w8_rocket_i8_ctx_create(3);check(ctx);
                bank=g1w8_rocket_i8_weights_pack_gw(ctx,4,k,n,weights.data(),32);check(bank);
            }
            for(int r=0;r<=4;r++){
                long c=ns(CLOCK_PROCESS_CPUTIME_ID),start=ns();
                tr->from_float(x.data(),q.data(),k);
                for(int b=0;b<g;b++){
                    a[b]=ggml_fp16_to_fp32(q[b].d);
                    for(int i=0;i<32;i++)mask[((i/4)%4)*k+b*32+i]=q[b].qs[i];
                }
                long call=ns();
                if(live)check(!g1w8_planes(ctx,mask.data(),raw.data(),bank,k));
                else raw=truth;
                long end=ns();
                for(int j=0;j<n;j++){
                    float32x4_t acc[2]{};
                    for(int b=0;b<g;b++){
                        auto p=&raw[b*4*n+j];
                        int32x4_t dots={p[0],p[n],p[2*n],p[3*n]};
                        auto y=vmulq_n_f32(vcvtq_f32_s32(dots),a[b]*scales[j*g+b]);
                        acc[b%2]=vaddq_f32(acc[b%2],y);
                    }
                    v[j]=vaddvq_f32(acc[0])+vaddvq_f32(acc[1]);
                }
                long done=ns(),cpu=ns(CLOCK_PROCESS_CPUTIME_ID)-c;
                check(raw==truth && !memcmp(v.data(),ref.data(),n*4));
                printf("exact %d %d %d %ld %ld %ld %ld\n",k,t,r,done-start,cpu,end-call,done-end);
            }
        }
        check(in.peek()==EOF);
        if(live){g1w8_rocket_i8_weights_free(ctx,bank);g1w8_rocket_i8_ctx_free(ctx);}
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    printf("ledger %lu %lu\n",counts[0],counts[1]);
}
