// SPDX-License-Identifier: AGPL-3.0-only
extern "C" {
int mix_step;
int mix_check();
}
static const int32_t *oracle;
static std::vector<int32_t> folded;
static unsigned complete[3];

// Only host emulation writes the synthetic planes. On device, compare
// every word before saving the actual final plane for FP32 reduction.
static int mix_verify(int first,const int32_t *src,int32_t *host){
    constexpr int cells=P*stripe;
    if(!oracle || first<0 || first>=H || first%stripe || mix_step<0 || mix_step>5)return -1;
#ifdef INK_RADIX8
    int r=first/stripe,begin=6*(mix_step%3);
    constexpr int products=6,shift=3;
#else
    constexpr int shift=4;
    int r=first/stripe,begin=mix_step?4*(mix_step-1):0;
    int products=!mix_step?18:mix_step==5?13:8;
#endif
    auto ref=oracle+first*18*P;
    for(int j=0;j<products;j++){
        auto want=ref+((begin+j)%18)*cells;
        if(host)memcpy(host+j*cells,want,cells*4);
        if(memcmp(src+j*cells,want,cells*4))return -1;
    }
    for(int j=products;j<18;j++){
        int block=begin/2+(j-products)/(shift+1),op=(j-products)%(shift+1);
        auto lo=ref+2*block*cells;
        for(int i=0;i<cells;i++){
            int64_t v=int64_t(lo[cells+i])*(1LL<<std::min(op+1,shift));
            if(op==shift)v+=lo[i];
            if(v<INT32_MIN || v>INT32_MAX)return -1;
            if(host)host[j*cells+i]=int32_t(v);
            if(src[j*cells+i]!=v)return -1;
        }
        if(op==shift){
            if(complete[r]&(1u<<block))return -1;
            memcpy(folded.data()+(9*r+block)*cells,src+j*cells,cells*4);
            complete[r]|=1u<<block;
        }
    }
    return 0;
}
extern "C" int mix_result(int first,const int32_t *src){
    return mix_verify(first,src,nullptr);
}
