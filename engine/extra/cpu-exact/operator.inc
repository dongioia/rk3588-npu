// SPDX-License-Identifier: AGPL-3.0-or-later
#include "../cpu-exact/quattro.inc"
static thread_local bool is_target=false;
static bool gqa_check=false;
static uint64_t gqa_calls[8]{};
extern "C" void r05_gqa_target(int active){is_target=active!=0;}
extern "C" void r05_gqa_qual(int active){gqa_check=active!=0;}
extern "C" void r05_gqa_stats(uint64_t* out){std::copy_n(gqa_calls,8,out);}
static bool gqa_apply(rk_npu_attention_f16_cache& c,const uint16_t* q,int rows,int start,float* out){
    static const bool enabled=[](){
        const auto* v=std::getenv("R05_GQA_CPU_EXACT");
        if(!v || !std::strcmp(v,"0"))return false;
        if(!std::strcmp(v,"1"))return true;
        throw Error{RK_NPU_ERR_PARAM};
    }();
    if(!enabled || !is_target)return false;
    if(rows!=128 || start<0 || start>384 || start%128 || c.h()!=4 || c.cfg.query_heads!=16 ||
       c.shape.key_dim!=256 || c.shape.value_dim!=256 || c.shape.shared_kv ||
       c.cfg.mask_mode!=RK_NPU_ATTENTION_F16_CAUSAL || c.cfg.max_capacity<start+rows ||
       c.v10_scratch.empty() || c.v10_length!=c.length || c.length!=start+rows)return false;
#ifdef RK_NPU_S02_ATTENTION
    if(c.direct)return false;
#endif
    quattro_gqa(c,q,rows,start,out,nullptr);
    if(gqa_check){
        std::vector<float> gold(size_t(c.cfg.query_heads)*rows*c.shape.key_dim);
        fast_gqa(c,q,rows,start,gold.data(),nullptr);
        if(std::memcmp(out,gold.data(),gold.size()*sizeof(float)))throw Error{RK_NPU_ERR_PARAM};
        ++gqa_calls[4];
    }
    ++gqa_calls[start/128];
    return true;
}
