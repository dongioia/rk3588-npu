// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_TRIAD
#include "stream.cpp"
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
#include "batch.inc"
template<int N> void measure(){
    Reference ref(false,(std::to_string(N)+".routed").c_str(),N,4);
    Gate gpu(ref);
    Batch<N> arm(ref,false,false);
    arm.pack_cpu();
    for(char mode:std::string("CAGCAGGACGACCAG")){
        auto t=Clock::now();
        const float *out;
        if(mode=='G'){
            gpu.prepare();
            gpu.dispatch(t);
            out=static_cast<const float*>(gpu.ptr[2]);
        }else if(mode=='A')out=arm.run(false,true,nullptr,true);
        else out=ref.run();
        double elapsed=ms(t);
        require(!memcmp(out,ref.expected.data(),ref.expected.size()*4),"shape mismatch");
        std::cout<<"shape "<<N<<" "<<mode<<" "<<elapsed<<std::endl;
    }
}
int main()try{
    ggml_cpu_init();
    measure<1>();measure<4>();measure<32>();
    std::cout<<"exact"<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
