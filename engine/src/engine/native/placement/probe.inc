// SPDX-License-Identifier: AGPL-3.0-only
#include <vulkan/vulkan.h>
#include "act_spv.h"
namespace act {
#define triad_spv act_spv
#include "integer_queue.inc"
#undef triad_spv
}
namespace {
static Vec captured, expected_activation;
void collect(Step &f,int) {
    if(f.n!=1 || f.layer!=11 || !captured.empty())return;
    auto save=[](T v,Vec &out,int n) {
        require(v->type==GGML_TYPE_F32 && ggml_is_contiguous(v) && ggml_nelements(v)==n,"capture shape");
        out.assign((float*)v->data,(float*)v->data+n);
    };
    save(f.gate_up,captured,2304*8);
    save(f.activated,expected_activation,1152*8);
}
void compare_activation(){
    require(!captured.empty(),"activation input");
    act::IntegerQueue queue(1,1152*8,1,1);
    memcpy(queue.ptr[1],captured.data(),captured.size()*4);
    queue.submit_work();queue.finish_work();
    size_t mismatch=0;
    float peak=0;
    for(size_t i=0;i<expected_activation.size();++i){
        float a=expected_activation[i],b=((float*)queue.ptr[2])[i];
        require(std::isfinite(a)&&std::isfinite(b),"finite");
        peak=std::max(peak,std::abs(a-b));
        mismatch+=memcmp(&a,&b,4)!=0;
    }
    std::cout<<"activation "<<expected_activation.size()<<" "<<mismatch<<" "<<peak<<std::endl;
}
}
