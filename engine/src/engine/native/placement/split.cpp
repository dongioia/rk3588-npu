// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_TRIAD
#include "stream.cpp"
#include "stream50.inc"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
namespace {
#include "integer_queue.inc"
struct Gate:IntegerQueue{
    Reference &ref;
    Tiles t;
    Gate(Reference &r,int cols):IntegerQueue(r.M,cols,groups,2),ref(r),t(false,r.M){
        auto w=static_cast<int32_t*>(ptr[1]);
        for(int j=0;j<cols;j++){
            t.weights((char*)r.w->data+j*r.w->nb[1],j);
            for(int g=0;g<72;g++){
                for(int k=0;k<8;k++)memcpy(w+(g*8+k)*cols+j,&t.w[(g*H+j)*32+4*k],4);
                memcpy(w+(576+g)*cols+j,&t.sub[j*72+g],4);
            }
            for(int b=0;b<9;b++)memcpy(w+(648+b)*cols+j,&t.block[j*9+b],4);
        }
    }
};
}
// SPDX-License-Identifier: AGPL-3.0-only
int main(int argc,char **argv)try{
    if(argc!=2)return 2;
    ggml_cpu_init();
    const std::string dir=argv[1];
    Reference ref(false,(dir+"/gpu.routed").c_str(),50,4);
    Reference large(false,(dir+"/npu.routed").c_str(),109,4);
    Small small(ref,false,false);
    small.pack_cpu();
    Projection big(large,false,false);
    big.pack_cpu();
    for(int cols:{1408,1024,1664}){
        auto setup=Clock::now();
        Gate gpu(ref,cols);
        std::cout<<"setup "<<cols<<" "<<ms(setup)<<std::endl;
        for(char mode:std::string("DHDHHDDHHDHDDHHDDH")){
            const float *out=nullptr,*other=nullptr;
            double wait=0,merge=0;
            auto t=Clock::now();
            if(mode=='H'){
#pragma omp parallel for num_threads(4) schedule(static)
                for(int i=0;i<50;i++)small.t.activation(static_cast<float*>(ref.x->data)+i*H,i);
                auto x=static_cast<int32_t*>(gpu.ptr[0]);
                for(int g=0;g<72;g++)
                    memcpy(x+g*50*8,&small.t.a[g*52*32],50*32);
                for(int i=0;i<50;i++)for(int b=0;b<9;b++)
                    memcpy(x+50*576+i*9+b,&small.t.act[i*72+8*b],4);
                memcpy(x+50*585,&ref.factor,4);
                gpu.submit_work();
                small.fused<false>(cols,H);
                other=big.run(false,true,nullptr,true);
                auto join=Clock::now();
                gpu.finish_work();
                wait=ms(join);
                join=Clock::now();
                for(int i=0;i<50;i++)
                    memcpy(&small.result[i*H],static_cast<const float*>(gpu.ptr[2])+i*cols,cols*4);
                merge=ms(join);
                out=small.result.data();
            }else{
                out=small.run(false,true,nullptr,true);
                other=big.run(false,true,nullptr,true);
            }
            double elapsed=ms(t);
            require(!memcmp(out,ref.expected.data(),ref.expected.size()*4),"50-row mismatch");
            require(!memcmp(other,large.expected.data(),large.expected.size()*4),"109-row mismatch");
            std::cout<<"split "<<cols<<" "<<mode<<" "<<elapsed<<" "<<wait<<" "<<merge<<std::endl;
        }
    }
    std::cout<<"exact"<<std::endl;return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
