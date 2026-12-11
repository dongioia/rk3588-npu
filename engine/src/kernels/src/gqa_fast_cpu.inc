// SPDX-License-Identifier: AGPL-3.0-or-later
// V10 experiment, included inside gqa_forward.inc's anonymous namespace.
#if defined(__linux__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(_OPENMP)
inline float32x4_t fast_gqa_widen(const uint16_t* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

// exp4 from this engine's rk_npu_attention_f16.cpp (not ggml long_exp4).
inline float32x4_t fast_gqa_exp4(float32x4_t x) {
    x=vmaxq_f32(x,vdupq_n_f32(-80.f));
    const auto nf=vrndmq_f32(vmlaq_n_f32(vdupq_n_f32(.5f),x,1.4426950408889634f));
    auto r=vsubq_f32(x,vmulq_n_f32(nf,.693145751953125f));
    r=vsubq_f32(r,vmulq_n_f32(nf,1.428606765330187e-6f));
    auto p=vdupq_n_f32(1.f/720.f);
    p=vfmaq_f32(vdupq_n_f32(1.f/120.f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.f/24.f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.f/6.f),p,r);
    p=vfmaq_f32(vdupq_n_f32(.5f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.f),p,r);
    const auto power=vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(nf),vdupq_n_s32(127)),23));
    return vmulq_f32(p,power);
}
#endif

void fast_gqa(rk_npu_attention_f16_cache& c,const uint16_t* q,int rows,int start,float* out,
              std::array<unsigned,4>* cores) {
#ifdef RK_NPU_S02_ATTENTION
    if(c.direct)throw Error{RK_NPU_ERR_PARAM};
#endif
#if defined(__linux__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(_OPENMP)
    const int d=c.shape.key_dim, groups=c.cfg.query_heads/c.h();
    if(c.v10_scratch.empty() || c.v10_length!=c.length || start+rows>c.v10_length ||
       c.shape.shared_kv || d!=c.shape.value_dim || d%32 || groups<1 ||
       groups*c.h()!=c.cfg.query_heads || c.cfg.mask_mode!=RK_NPU_ATTENTION_F16_CAUSAL)
        throw Error{RK_NPU_ERR_PARAM};
    const float f=c.cfg.softmax_scale>0 ? c.cfg.softmax_scale : 1.0f/std::sqrt(float(d));
    // Keep the controller's encoded scale, but never narrow scaled Q, scores or PV.
    const float scale=widen(half(f));
    int bad=0, team=0;
#pragma omp parallel num_threads(4) reduction(|:bad)
    {
        const int tid=omp_get_thread_num();
        if(!tid)team=omp_get_num_threads();
        unsigned cpus=0;
        auto sample=[&]{
            if(cores){
                const int cpu=sched_getcpu();
                if(cpu<0 || cpu>=8)bad|=1;
                else cpus|=1u<<cpu;
            }
        };
        auto* scores=c.v10_scratch.data()+size_t(tid)*(size_t(c.cfg.max_capacity)+2*size_t(d));
        auto* scaled=scores+c.cfg.max_capacity;
        auto* sums=scaled+d;
#pragma omp for schedule(static) nowait
        for(int task=0;task<c.cfg.query_heads*rows;++task){
            sample();
            const int kh=(task/rows)/groups, length=start+task%rows+1;
            const auto* query=q+size_t(task)*d;
            const auto* key=c.v10_key.data()+c.v10_offset(kh,0,d);
            const auto* value=c.v10_value.data()+c.v10_offset(kh,0,d);
            for(int j=0;j<d;j+=4)vst1q_f32(scaled+j,vmulq_n_f32(fast_gqa_widen(query+j),scale));
            float max_score=-INFINITY;
            bool finite=true;
            for(int t=0;t<length;++t){
                const auto* k=key+size_t(t)*d;
                const auto zero=vdupq_n_f32(0);
                auto a=zero,b=zero,e=zero,g=zero;
                for(int j=0;j<d;j+=16){
                    a=vfmaq_f32(a,vld1q_f32(scaled+j),fast_gqa_widen(k+j));
                    b=vfmaq_f32(b,vld1q_f32(scaled+j+4),fast_gqa_widen(k+j+4));
                    e=vfmaq_f32(e,vld1q_f32(scaled+j+8),fast_gqa_widen(k+j+8));
                    g=vfmaq_f32(g,vld1q_f32(scaled+j+12),fast_gqa_widen(k+j+12));
                }
                const float s=vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(e,g)));
                scores[t]=s;
                finite &= std::isfinite(s);
                max_score=std::max(max_score,s);
            }
            if(!finite){bad|=1;continue;}
            const auto mx=vdupq_n_f32(max_score);
            auto accum=vdupq_n_f32(0);
            int t=0;
            for(;t+4<=length;t+=4){
                const auto w=fast_gqa_exp4(vsubq_f32(vld1q_f32(scores+t),mx));
                vst1q_f32(scores+t,w);
                accum=vaddq_f32(accum,w);
            }
            float mass=vaddvq_f32(accum);
            for(;t<length;++t){
                scores[t]=vgetq_lane_f32(fast_gqa_exp4(vdupq_n_f32(scores[t]-max_score)),0);
                mass+=scores[t];
            }
            if(!(mass>0) || !std::isfinite(mass)){bad|=1;continue;}
            std::fill_n(sums,d,0.f);
            for(t=0;t<length;++t){
                const auto* v=value+size_t(t)*d;
                const float w=scores[t];
                for(int j=0;j<d;j+=4)
                    vst1q_f32(sums+j,vfmaq_n_f32(vld1q_f32(sums+j),fast_gqa_widen(v+j),w));
            }
            auto* output=out+size_t(task)*d;
            const float inv=1.f/mass;
            for(int j=0;j<d;j+=4)vst1q_f32(output+j,vmulq_n_f32(vld1q_f32(sums+j),inv));
            for(int j=0;j<d;++j)bad|=!std::isfinite(output[j]);
            sample();
        }
        if(cores)(*cores)[tid]=cpus;
    }
    if(bad || team!=4)throw Error{RK_NPU_ERR_PARAM};
#else
    (void)c;(void)q;(void)rows;(void)start;(void)out;(void)cores;
    throw Error{RK_NPU_ERR_PARAM};
#endif
}
