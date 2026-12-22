// SPDX-License-Identifier: AGPL-3.0-only
// One immutable model per process, one serial graph, four workers.
#include <map>
#include <array>
namespace traffic {
struct alignas(16) Codes { int8_t q[2][4][32]; };
using Wide=std::array<uint16_t,8>;
struct Delta { uint16_t base,lo[4],hi[2]; };
static_assert(sizeof(Delta)==14 && sizeof(Codes)==256 && sizeof(Wide)==16,"Q8 layout");
struct Bank {
    std::vector<Codes> codes;
    std::vector<Wide> wide,esc;
    std::vector<Delta> delta;
    uint16x8_t unpack(int i) const {
        auto &d=delta[i];
        if(d.base==65535)return vld1q_u16(esc[d.lo[0]].data());
        auto x=vld1_u16(d.lo);
        uint32_t bits;
        memcpy(&bits,d.hi,4);
        auto low=vmovl_u8(vcreate_u8(bits));
        auto y=vorr_u16(vget_low_u16(low),vshl_n_u16(vshr_n_u16(x,12),8));
        return vaddq_u16(vcombine_u16(vand_u16(x,vdup_n_u16(4095)),y),vdupq_n_u16(d.base));
    }
    void pack(const block_q8_0 *w,int rows,int nb){
        int count=rows/4*(nb/2);
        codes.resize(count);wide.resize(count);delta.resize(count);
        for(int i=0;i<count;i++){
            int r=i/(nb/2)*4,g=i%(nb/2)*2;
            auto &s=wide[i];
            for(int p=0;p<2;p++)for(int j=0;j<4;j++){
                auto &b=w[(r+j)*nb+g+p];
                memcpy(codes[i].q[p][j],b.qs,32);
                memcpy(&s[4*p+j],&b.d,2);
            }
            auto &d=delta[i];
            d.base=*std::min_element(s.begin(),s.end());
            if(d.base==65535 || *std::max_element(s.begin(),s.end())-d.base>4095){
                GGML_ASSERT(esc.size()<65536);
                d.base=65535;d.lo[0]=uint16_t(esc.size());esc.push_back(s);
            }else{
                uint8_t bytes[4];
                for(int j=0;j<4;j++){
                    unsigned y=s[j+4]-d.base;
                    d.lo[j]=(s[j]-d.base)|((y>>8)<<12);
                    bytes[j]=uint8_t(y);
                }
                memcpy(d.hi,bytes,4);
            }
            Wide test;
            vst1q_u16(test.data(),unpack(i));
            GGML_ASSERT(test==s);
        }
    }
    template<bool compact>
    void run(const block_q8_0 *a,int nb,float *out) const {
        int stride=nb/2;
        for(int i=0;i<int(codes.size());i+=stride){
            float32x4_t sums[2][4]{};
            for(int g=0;g<stride;g++){
                auto bits=compact?unpack(i+g):vld1q_u16(wide[i+g].data());
                auto h=vreinterpretq_f16_u16(bits);
                #pragma GCC unroll 2
                for(int p=0;p<2;p++){
                    auto &b=a[2*g+p];
                    auto f=vcvt_f32_f16(p?vget_high_f16(h):vget_low_f16(h));
                    auto scales=vmulq_n_f32(f,GGML_CPU_FP16_TO_FP32(b.d));
                    auto l=vld1q_s8(b.qs),u=vld1q_s8(b.qs+16);
                    #pragma GCC unroll 4
                    for(int j=0;j<4;j++){
                        auto q=codes[i+g].q[p][j];
                        auto dot=vdotq_s32(vdupq_n_s32(0),vld1q_s8(q),l);
                        dot=vdotq_s32(dot,vld1q_s8(q+16),u);
                        sums[p][j]=vaddq_f32(sums[p][j],vmulq_n_f32(vcvtq_f32_s32(dot),scales[j]));
                    }
                }
            }
            for(int j=0;j<4;j++)out[j]=vaddvq_f32(sums[0][j])+vaddvq_f32(sums[1][j]);
            out+=4;
        }
    }
};
struct alignas(64) Worker {
    std::map<const void*,Bank> banks;
    size_t refused=0;
};
static Worker cache[4];
static bool apply(const ggml_tensor *w,int ith,int nth,int mode,int nb,int n,const block_q8_0 *a,float *out){
    if(nth!=4 || n%16 || nb%2 || nb>152 ||
       !(strstr(w->name,".ffn_gate.weight") || strstr(w->name,".ffn_up.weight") ||
         strstr(w->name,".ffn_down.weight")))return false;
    auto &c=cache[ith];
    if(mode==5){c.refused++;return false;}
    int rows=n/4,offset=ith*rows;
    auto src=static_cast<const block_q8_0*>(w->data)+offset*nb;
    auto it=c.banks.find(src);
    if(it==c.banks.end()){
        try{
            Bank b;
            b.pack(src,rows,nb);
            it=c.banks.emplace(src,std::move(b)).first;
        }catch(const std::bad_alloc &){
            c.refused++;
            auto trait=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
            for(int i=0;i<rows;i++)trait->vec_dot(nb*32,out+offset+i,0,src+i*nb,0,a,0,1);
            return true;
        }
    }
    if(mode==3)it->second.run<false>(a,nb,out+offset);
    else it->second.run<true>(a,nb,out+offset);
    return true;
}
}
extern "C" __attribute__((visibility("default"))) void rk_bytes(size_t *v){
    for(auto &c:traffic::cache){
        v[0]+=c.banks.size();v[3]+=c.refused;c.refused=0;
        for(auto &item:c.banks){
            v[1]+=item.second.codes.size();v[2]+=item.second.esc.size();
        }
    }
}
