// SPDX-License-Identifier: AGPL-3.0-only
// Only the first GGML worker owns the queue. The CPU keeps all decode columns.
#include <vulkan/vulkan.h>
#include "triad_spv.h"
#include <memory>
#include <stdexcept>
namespace joint {
void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
double ms(Clock::time_point t){return elapsed(t);}
#include "integer_queue.inc"
struct W {__fp16 d;uint8_t q[16];};
struct X {__fp16 d;int8_t q[32];};
static_assert(sizeof(W)==18 && sizeof(X)==34);
static std::unique_ptr<IntegerQueue> queue;
static std::map<const void*,std::vector<int32_t>> bank;
static int width;
static size_t calls;
static double prepare_ms;
static void run(int cols,int stride,const void *weights,const void *input,float *out) noexcept {
    try{
        if(!out){
            if(!queue){
                width=cols;
                queue=std::make_unique<IntegerQueue>(64,cols,128,1);
            }
            require(width==cols,"shape");
            auto &record=bank[weights];
            if(record.empty()){
                auto start=Clock::now();
                const W *w=(const W*)weights;
                record.resize(64*5*cols);
                for(int j=0;j<cols;j++)for(int b=0;b<64;b++){
                    auto &v=w[j*64+b];
                    for(int t=0;t<4;t++)memcpy(&record[(5*b+t)*cols+j],v.q+4*t,4);
                    float d=v.d;memcpy(&record[(5*b+4)*cols+j],&d,4);
                }
                prepare_ms+=elapsed(start);
            }
            memcpy(queue->ptr[1],record.data(),record.size()*4);
            auto dst=(int32_t*)queue->ptr[0];
            const X *x=(const X*)input;
            for(int u=0;u<64*128;u++){
                memcpy(dst+9*u,x[u].q,32);
                float d=x[u].d;memcpy(dst+9*u+8,&d,4);
            }
            queue->submit_work();
        }else{
            queue->finish_work();
            for(int i=0;i<64;i++)memcpy(out+i*stride,(float*)queue->ptr[2]+i*cols,cols*4);
            ++calls;
        }
    }catch(const std::exception &e){std::cerr<<e.what()<<std::endl;std::abort();}
}
}
