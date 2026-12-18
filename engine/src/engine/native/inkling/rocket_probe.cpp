// SPDX-License-Identifier: AGPL-3.0-only
// Test one routed expert projection. Use only under the board supervisor.
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void* g1w8_rocket_i8_weights_pack(void*,int,int,int,const int8_t*);
void g1w8_rocket_i8_weights_free(void*,void*);
size_t g1w8_rocket_i8_weights_bytes(const void*);
int g1w8_rocket_matmul_int8_prepacked(void*,int,int,int,const int8_t*,int32_t*,void*);
void g1w8_ledger(uint64_t*);
}
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int32_t dot(const int8_t *a,const int8_t *b,int k) {
    auto u=vdupq_n_s32(0),v=u,w=u,x=u;
    for(int i=0;i<k;i+=64){
        u=vdotq_s32(u,vld1q_s8(a+i),vld1q_s8(b+i));
        v=vdotq_s32(v,vld1q_s8(a+i+16),vld1q_s8(b+i+16));
        w=vdotq_s32(w,vld1q_s8(a+i+32),vld1q_s8(b+i+32));
        x=vdotq_s32(x,vld1q_s8(a+i+48),vld1q_s8(b+i+48));
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(u,v),vaddq_s32(w,x)));
}
struct Resident {
    void *ctx=nullptr,*weights=nullptr;
    ~Resident(){
        if(weights)g1w8_rocket_i8_weights_free(ctx,weights);
        if(ctx)g1w8_rocket_i8_ctx_free(ctx);
    }
};
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    std::string mode(argv[1]);
    check(mode=="cpu"||mode=="rocket","mode");
    std::ifstream in(argv[2],std::ios::binary);
    int32_t dims[3]{};
    in.read((char*)dims,sizeof dims);
    int m=dims[0], k=dims[1], n=dims[2];
    check(in && m>=1&&m<=128&&n==2304&&(k==1152||k==2304),"shape");
    int padded=(m+3)/4*4;
    std::vector<int8_t>b(k*n),a(k*padded);
    in.read((char*)b.data(),b.size()); in.read((char*)a.data(),m*k);
    check(in && in.peek()==EOF,"fixture");
    std::vector<int32_t>expected(padded*n),actual(padded*n);
    auto cpu=[&]{
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<m*n;i++)expected[i]=dot(a.data()+(i/n)*k,b.data()+(i%n)*k,k);
    };
    cpu();
    for(int i=0;i<m*n;i+=257){
        int sum=0;
        for(int j=0;j<k;j++)sum+=int(a[i/n*k+j])*b[i%n*k+j];
        check(expected[i]==sum,"CPU oracle");
    }
    std::cout<<"shape "<<m<<" "<<padded<<" "<<k<<" "<<n<<std::endl;
    Resident r;
    if(mode=="rocket"){
        auto start=Clock::now();
        r.ctx=g1w8_rocket_i8_ctx_create(3);check(r.ctx,"context");
        double init=ms(start);start=Clock::now();
        r.weights=g1w8_rocket_i8_weights_pack(r.ctx,padded,k,n,b.data());
        check(r.weights,"pack");
        std::cout<<"resident "<<init<<" "<<ms(start)<<" "<<g1w8_rocket_i8_weights_bytes(r.weights)<<std::endl;
    }
    for(int j=0;j<6;j++){
        auto start=Clock::now();cpu();double host=ms(start);
        if(mode=="cpu"){std::cout<<"cpu "<<host<<std::endl;continue;}
        std::fill(actual.begin(),actual.end(),INT32_MIN);
        start=Clock::now();
        int rc=g1w8_rocket_matmul_int8_prepacked(r.ctx,padded,k,n,a.data(),actual.data(),r.weights);
        double device=ms(start);
        check(!rc&&actual==expected,"projection mismatch");
        std::cout<<"pair "<<host<<" "<<device<<std::endl;
    }
    uint64_t stats[2]{};g1w8_ledger(stats);
    check(mode=="cpu"?stats[0]==0:stats[0]>0,"submission count");
    std::cout<<"jobs "<<stats[0]<<" "<<stats[1]<<std::endl;
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
