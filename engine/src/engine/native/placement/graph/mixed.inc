// SPDX-License-Identifier: AGPL-3.0-only
// Recover integer codes with GGML's own decoder. Only the temporary
// single-block copy gets unit scales and zero minima.
struct Factors { float d, min; };
static bool supported(ggml_type t){
    return t==GGML_TYPE_Q4_K || t==GGML_TYPE_Q5_K ||
           t==GGML_TYPE_Q6_K || t==GGML_TYPE_IQ4_XS;
}
template<class Block>
static void unpack_codes(ggml_type type,const Block &src,int *dst,Factors &scale){
    constexpr int stride=6144;
    Block tmp=src;
    int f[16];
    if constexpr(std::is_same_v<Block,block_q6_K>){
        scale={ggml_fp16_to_fp32(src.d),0};
        tmp.d=ggml_fp32_to_fp16(1);
        for(int g=0;g<16;g++){
            f[g]=uint8_t(src.scales[g]);
            tmp.scales[g]=1;
        }
    }else if constexpr(std::is_same_v<Block,block_iq4_xs>){
        scale={ggml_fp16_to_fp32(src.d),0};
        tmp.d=ggml_fp32_to_fp16(1);
        memset(tmp.scales_l,0x11,sizeof(tmp.scales_l));
        tmp.scales_h=0xaaaa;
        for(int g=0;g<8;g++){
            int lo=(src.scales_l[g/2]>>(4*(g%2)))&15;
            int hi=(src.scales_h>>(2*g))&3;
            f[2*g]=f[2*g+1]=uint8_t(lo+16*hi-32);
        }
    }else{
        scale={ggml_fp16_to_fp32(src.data.data.d),ggml_fp16_to_fp32(src.data.data.dmin)};
        tmp.data.data.d=ggml_fp32_to_fp16(1);
        tmp.data.data.dmin=0;
        auto s=src.scales;
        for(int g=0;g<8;g++){
            int a=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            int b=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            f[2*g]=f[2*g+1]=a+256*b;
        }
        for(int i=0;i<12;i++)tmp.scales[i]=(i<4 || i>=8);
    }
    alignas(64) float v[256];
    ggml_get_type_traits(type)->to_float(&tmp,v,256);
    for(int i=0;i<64;i++){
        uint32_t word=0;
        for(int j=0;j<4;j++){
            float x=v[4*i+j];
            require(x>=-128 && x<=127 && int(x)==x,"integer code");
            word|=uint32_t(uint8_t(int(x)))<<(8*j);
        }
        memcpy(dst+i*stride,&word,4);
    }
    for(int i=0;i<16;i++)dst[(64+i)*stride]=f[i];
}
static void pack_mixed(ggml_type t,const void *src,int *dst,Factors *f){
    for(int i=0;i<9;i++,dst+=80*6144){
        switch(t){
#define PACK(T,B) case T: unpack_codes(t,static_cast<const B*>(src)[i],dst,f[i]);break
            PACK(GGML_TYPE_Q4_K,block_q4_K);
            PACK(GGML_TYPE_Q5_K,block_q5_K);
            PACK(GGML_TYPE_Q6_K,block_q6_K);
            PACK(GGML_TYPE_IQ4_XS,block_iq4_xs);
#undef PACK
            default:throw std::runtime_error("unsupported pair");
        }
    }
}
static float reduce_mixed(ggml_type t,const block_q8_K *a,const int *out,const Factors *f){
    float y=0;
    for(int i=0;i<9;i++,out+=12288){
        float d=a[i].d*f[i].d, mn=a[i].d*f[i].min;
        if(t==GGML_TYPE_Q5_K){
            y+=std::fma(d,float(out[6144]),-(mn*out[0]));
        }else{
            if(t==GGML_TYPE_Q4_K)y=std::fma(-mn,float(out[0]),y);
            y=std::fma(d,float(out[6144]),y);
        }
    }
    return y;
}
