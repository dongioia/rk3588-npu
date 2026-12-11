// SPDX-License-Identifier: AGPL-3.0-or-later
// Included in the pinned CP59 attention TU; the engine calls this after its usual KV append.
#include <cstdio>
#if defined(__linux__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(_OPENMP)
#include <omp.h>
#include <sched.h>
#endif
#include <sys/ioctl.h>
#include "../../../extra/rocket_pin_core.h"
namespace sequence { void set_gqa_scope(bool); }
namespace {
struct GqaScope {
    GqaScope() { sequence::set_gqa_scope(true); }
    ~GqaScope() { sequence::set_gqa_scope(false); }
    GqaScope(const GqaScope&) = delete;
};

#ifdef RK_NPU_S02_ATTENTION
template<class KeyHead,class ValueBlock>
#endif
void independent_gqa(const rk_npu_attention_f16_cache& c, const uint16_t* q,
                     int rows, int start, float* output
#ifdef RK_NPU_S02_ATTENTION
                     ,const KeyHead& key_head,const ValueBlock& value_block
#endif
                     ) {
    const int d = c.shape.key_dim, tile = c.cfg.kv_tile;
    const int groups = c.cfg.query_heads / c.h();
    if (c.shape.shared_kv || d != c.shape.value_dim || d % 32 || groups < 1 ||
        groups * c.h() != c.cfg.query_heads || c.cfg.mask_mode != RK_NPU_ATTENTION_F16_CAUSAL)
        throw Error{RK_NPU_ERR_PARAM};
#ifndef RK_NPU_S02_ATTENTION
    const auto& key = c.key;
    const auto& value = c.value;
#endif
    const int count = c.cfg.query_heads * rows;
    // Keep allocation outside the OpenMP region; no exceptions across workers.
    std::vector<double> work(size_t(count)*(start+rows+d));
    std::vector<float> queries(size_t(count)*d);
    int bad = 0;
#pragma omp parallel for num_threads(4) schedule(static) reduction(|:bad)
    for (int task = 0; task < count; ++task) {
        const int h = task / rows, kh = h / groups, length = start + task % rows + 1;
        const auto* query = q + size_t(task) * d;
        auto* scores = work.data() + size_t(task) * (start+rows+d);
        auto* sums = scores + start+rows;
        const float f = c.cfg.softmax_scale > 0 ? c.cfg.softmax_scale : 1.0f/std::sqrt(float(d));
        const float s = widen(half(f));
        auto* scaled = queries.data()+size_t(task)*d;
        for (int ch = 0; ch < d; ++ch) scaled[ch] = widen(half(widen(query[ch])*s));
        for (int t = 0; t < length; ++t) {
#ifdef RK_NPU_S02_ATTENTION
            const auto* key_row=key_head(kh)+size_t(t/16)*16*d+size_t(t%16)*32;
#else
            const size_t base = size_t(kh) * c.capacity * d + size_t(t/16)*16*d + size_t(t%16)*32;
#endif
            double dot = 0;
            for (int kb = 0; kb < d/32; ++kb) {
#ifdef RK_NPU_S02_ATTENTION
                const auto* k=key_row+size_t(kb)*16*32;
#else
                const auto* k = key.data() + base + size_t(kb)*16*32;
#endif
                for (int lane = 0; lane < 32; ++lane) {
                    dot += double(scaled[kb*32+lane]) * double(widen(k[lane]));
                }
            }
            scores[t] = widen(half(float(dot)));
            bad |= !std::isfinite(scores[t]);
        }
        const double max = *std::max_element(scores,scores+length);
        double mass = 0;
        for (int t = 0; t < length; ++t) { scores[t] = std::exp(scores[t]-max); mass += scores[t]; }
        for (int t = 0; t < length; ++t) {
            const int within = t % tile;
#ifdef RK_NPU_S02_ATTENTION
            const auto* v=value_block(kh,t/tile)+(within/32)*512+within%32;
#else
            const auto* v = value.data()+c.voffset(kh,t/tile)+(within/32)*512+within%32;
#endif
            for (int ch = 0; ch < d; ++ch) {
                const auto at = (size_t(ch/16)*(tile/32)*16 + ch%16)*32;
                sums[ch] += scores[t]*double(widen(v[at]));
            }
        }
        for (int ch = 0; ch < d; ++ch) {
            output[size_t(task)*d+ch] = float(sums[ch]/mass);
            bad |= !std::isfinite(output[size_t(task)*d+ch]);
        }
    }
    if (bad) throw Error{RK_NPU_ERR_PARAM};
}

#include "gqa_fast_cpu.inc"
#include "../../../extra/cpu-exact/operator.inc"

// S01 writes this stage marker immediately after the second CPU prefill.
bool v10_check_this_call(int rows,int start){
    if(!v10_gqa_check_enabled())return false;
    if(rows>1)return start==384;
    if(start<512 || start>=520)return false;
    const char* path=std::getenv("ROCK_PROGRESS");
    if(!path)return false;
    auto* file=std::fopen(path,"rb");
    if(!file)return false;
    char phase[64]{};
    const auto count=std::fread(phase,1,sizeof(phase),file);
    std::fclose(file);
    constexpr char marker[]="timed 128-token decode started";
    return count==sizeof(marker)-1 && !std::memcmp(phase,marker,count);
}

void v10_compare_mirror(const rk_npu_attention_f16_cache& c,int start,int len,
    const std::vector<uint16_t>& k,const std::vector<uint16_t>& v){
    const int d=c.shape.key_dim;
    if(c.v10_length!=len || c.v10_scratch.empty())throw Error{RK_NPU_ERR_PARAM};
    const size_t span=size_t(len)*d;
    for(int kh=0;kh<c.h();++kh){
        const size_t packed=size_t(kh)*span, mirror=c.v10_offset(kh,0,d);
        for(size_t i=0;i<span;++i){
            if(k[packed+i]==c.v10_key[mirror+i] && v[packed+i]==c.v10_value[mirror+i])continue;
            std::fprintf(stderr,"V10_GQA_MIRROR_MISMATCH start=%d head=%d pos=%zu channel=%zu "
                "key=%04x/%04x value=%04x/%04x (dump/mirror)\n",start,kh,i/d,i%d,
                unsigned(k[packed+i]),unsigned(c.v10_key[mirror+i]),
                unsigned(v[packed+i]),unsigned(c.v10_value[mirror+i]));
            throw Error{RK_NPU_ERR_PARAM};
        }
    }
}

void v10_compare_output(const rk_npu_attention_f16_cache& c,int start,int rows,
    const float* observed,const float* reference,const std::array<unsigned,4>& cores){
    // Preserve the P2a decode metric. For prefill, compare each head/query row.
    const size_t vectors=rows==1 ? 1 : size_t(c.cfg.query_heads)*rows;
    const size_t width=size_t(c.shape.key_dim)*(rows==1 ? c.cfg.query_heads : 1);
    double cos=1,max_abs=0;
    bool finite=true;
    for(size_t row=0;row<vectors;++row){
        double dot=0,oo=0,rr=0,row_max=0;
        for(size_t i=row*width;i<(row+1)*width;++i){
            const double a=observed[i],b=reference[i];
            finite &= std::isfinite(a) && std::isfinite(b);
            dot+=a*b;oo+=a*a;rr+=b*b;row_max=std::max(row_max,std::abs(a-b));
        }
        const double row_cos=oo>0 && rr>0 ? dot/std::sqrt(oo*rr) : (row_max==0 ? 1.0 : 0.0);
        finite &= std::isfinite(row_cos);
        cos=std::min(cos,row_cos);
        max_abs=std::max(max_abs,row_max);
    }
    if(rows>1)std::fprintf(stderr,
        "V10_GQA_PREFILL start=%d cache=%llu rows=%d max_abs=%.12g cos=%.12g finite=%d mirror=exact cores=%x,%x,%x,%x\n",
        start,static_cast<unsigned long long>(c.identity),rows,max_abs,cos,int(finite),cores[0],cores[1],cores[2],cores[3]);
    else std::fprintf(stderr,
        "V10_GQA_CHECK start=%d cache=%llu max_abs=%.12g cos=%.12g finite=%d mirror=exact cores=%x,%x,%x,%x\n",
        start,static_cast<unsigned long long>(c.identity),max_abs,cos,int(finite),cores[0],cores[1],cores[2],cores[3]);
    if(!finite || cos<0.999)throw Error{RK_NPU_ERR_PARAM};
}
}

extern "C" int rk_npu_v8_12_gqa_forward(rk_npu_ctx* ctx, rk_npu_attention_f16_workspace* w,
    rk_npu_attention_f16_cache* c, const uint16_t* q, int rows, int start, float* out, int rocket) {
    if (!ctx || !w || !c || !q || !out || rows < 1 || rows > 128 || start < 0 ||
        (rocket != 0 && rocket != 1) || (rocket && rows != 1)) return RK_NPU_ERR_PARAM;
    if (rocket) {
#ifdef RK_NPU_S02_ATTENTION
        if(c->direct)return api([&]{
            context(ctx,w->lease.domain);
            Lock lw(w->busy),lc(c->busy);
            run_direct_gqa(*w,*c,q,start,out);
        });
#endif
        // API owns the workspace/cache locks; scope is strictly synchronous, M=1 only.
        GqaScope guard;
        return rk_npu_attention_f16_run(ctx,w,c,q,rows,start,out,nullptr,nullptr);
    }
    const bool compare=v10_check_this_call(rows,start);
    const bool fast=compare || (v10_gqa_fast_enabled() && (rows==1 || v10_gqa_fast_rows_enabled()));
    return api([&] {
        // The dump owns the cache lock. Call it before acquiring either lock here.
        std::vector<uint16_t> mirror_ref_k,mirror_ref_v;
        if(compare){
#ifdef RK_NPU_S02_ATTENTION
            if(c->direct)throw Error{RK_NPU_ERR_PARAM};
#endif
            if(start>4096-rows)throw Error{RK_NPU_ERR_PARAM};
            const int len=start+rows;
            const auto elements=size_t(c->h())*len*c->shape.key_dim;
            mirror_ref_k.resize(elements);
            mirror_ref_v.resize(elements);
            check(rk_npu_v8_12_dump_kv(c,mirror_ref_k.data(),mirror_ref_v.data(),elements,len));
        }
        context(ctx,w->lease.domain);
        Lock lw(w->busy), lc(c->busy);
        compatible(*w,*c);
        if (c->poisoned || c->lut_exp || start > c->length || rows > c->length - start)
            throw Error{RK_NPU_ERR_PARAM};
        std::array<unsigned,4> cores{};
        if(fast){
            if(compare)v10_compare_mirror(*c,start,start+rows,mirror_ref_k,mirror_ref_v);
            if(!compare && gqa_apply(*c,q,rows,start,out))return;
            try{fast_gqa(*c,q,rows,start,out,compare?&cores:nullptr);}
            catch(const Error&){
                if(compare)std::fprintf(stderr,"V10_GQA_FAST_ERROR start=%d\n",start);
                throw;
            }
            if(!compare)return;
        }
        std::vector<float> reference;
        if(compare)reference.resize(size_t(c->cfg.query_heads)*rows*c->shape.key_dim);
        auto* output=compare?reference.data():out;
#ifdef RK_NPU_S02_ATTENTION
        if(c->direct)c->read_direct([&](const auto&,const auto& k,const auto& v){
            independent_gqa(*c,q,rows,start,output,k,v);
        });
        else independent_gqa(*c,q,rows,start,output,
            [&](int h){return c->key.data()+size_t(h)*c->capacity*c->shape.key_dim;},
            [&](int h,int b){return c->value.data()+c->voffset(h,b);});
#else
        independent_gqa(*c,q,rows,start,output);
#endif
        if(compare)v10_compare_output(*c,start,rows,out,reference.data(),cores);
    });
}

extern "C" int rk_npu_v8_12_dump_kv(rk_npu_attention_f16_cache* c, uint16_t* keys,
                                   uint16_t* values, size_t elements, int length) {
    if (!c || !keys || !values || length < 1 || length > 4096) return RK_NPU_ERR_PARAM;
    return api([&] {
        Lock lc(c->busy);
        const int d = c->shape.key_dim, tile = c->cfg.kv_tile;
        if (c->poisoned || c->length != length || c->shape.shared_kv || d != c->shape.value_dim ||
            d % 32 || tile % 32 || elements != size_t(c->h())*length*d) throw Error{RK_NPU_ERR_PARAM};
#ifdef RK_NPU_S02_ATTENTION
        if(c->direct){
            c->read_direct([&](const auto& layout,const auto& k,const auto& v){
                for(int h=0;h<c->h();++h)for(int t=0;t<length;++t){
                    const auto* key=k(h);const auto* val=v(h,t/tile);
                    for(int ch=0;ch<d;++ch){
                        const auto out=(size_t(h)*length+t)*d+ch;
                        keys[out]=key[layout.k_index(d,t,ch)];
                        values[out]=val[layout.v_index(tile,t%tile,ch)];
                    }
                }
            });
            return;
        }
#endif
        for (int h = 0; h < c->h(); ++h) for (int t = 0; t < length; ++t) for (int ch = 0; ch < d; ++ch) {
            const auto out = (size_t(h)*length+t)*d+ch;
            const auto ki = size_t(h)*c->capacity*d+((size_t(t/16)*(d/32)+ch/32)*16+t%16)*32+ch%32;
            const int inner = t%tile;
            const auto vi = c->voffset(h,t/tile)+((size_t(ch/16)*(tile/32)+inner/32)*16+ch%16)*32+inner%32;
            keys[out]=c->key.data()[ki]; values[out]=c->value.data()[vi];
        }
    });
}
