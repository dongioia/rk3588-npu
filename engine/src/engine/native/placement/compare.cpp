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
    Gate(Reference &r):IntegerQueue(r.M,H,groups,2),ref(r),t(false,r.M){
        auto w=static_cast<int32_t*>(ptr[1]);
        for(int j=0;j<H;j++){
            t.weights((char*)r.w->data+j*r.w->nb[1],j);
            for(int g=0;g<72;g++){
                for(int k=0;k<8;k++)memcpy(w+(g*8+k)*H+j,&t.w[(g*H+j)*32+4*k],4);
                memcpy(w+(576+g)*H+j,&t.sub[j*72+g],4);
            }
            for(int b=0;b<9;b++)memcpy(w+(648+b)*H+j,&t.block[j*9+b],4);
        }
    }
    void prepare(){
        auto x=static_cast<int32_t*>(ptr[0]);
        for(int i=0;i<ref.M;i++){
            t.activation((float*)ref.x->data+i*H,i);
            for(int b=0;b<9;b++)memcpy(x+ref.M*576+i*9+b,&t.act[i*72+8*b],4);
        }
        memcpy(x,t.a.data(),t.a.size());
        memcpy(x+ref.M*585,&ref.factor,4);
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
    auto start=Clock::now();
    Gate gpu(ref);
    std::cout<<"gpu_setup "<<ms(start)<<std::endl;
    start=Clock::now();
    Small small(ref,false,false);
    small.pack_cpu();
    std::cout<<"arm_setup "<<ms(start)<<std::endl;
    Projection big(large,false,false);
    big.pack_cpu();
    for(char mode:std::string("CGASPDCGASPD DPSAGC DPSAGC CGASPD")){
        if(mode==' ')continue;
        const float *out=nullptr,*other=nullptr;
        auto t=Clock::now();
        if(mode=='G'||mode=='P'||mode=='S'){
            gpu.prepare();
            gpu.submit_work();
            if(mode=='P')other=big.run(false,true,nullptr,true);
            gpu.finish_work();
            out=static_cast<const float*>(gpu.ptr[2]);
            if(mode=='S')other=big.run(false,true,nullptr,true);
        }else if(mode=='C')out=ref.run();
        else{
            out=small.run(false,true,nullptr,true);
            if(mode=='D')other=big.run(false,true,nullptr,true);
        }
        double elapsed=ms(t);
        require(!memcmp(out,ref.expected.data(),ref.expected.size()*4),"50-row mismatch");
        if(other)require(!memcmp(other,large.expected.data(),large.expected.size()*4),"109-row mismatch");
        std::cout<<"timing "<<mode<<" "<<elapsed<<std::endl;
    }
    std::cout<<"exact"<<std::endl;return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
