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
#include "value.inc"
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
