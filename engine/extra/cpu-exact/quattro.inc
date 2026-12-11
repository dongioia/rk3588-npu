// SPDX-License-Identifier: AGPL-3.0-or-later
// GQA microkernel: four sibling query heads of ONE KV head at the SAME
// position t (groups==4, d==256). One task per (kv-head, t) pair. The four
// heads share the causal limit (start+t+1), every K/V fp16 load and
// widening, and one PV traversal, so each converted K/V vector feeds all
// four dot products and all four PV accumulators. Each head keeps the stock
// NEON order of fast_gqa: its own (a,b,e,g) dot accumulators over
// 16-element blocks with the vaddvq reduction tree, exp4 mass in
// four-element blocks with the scalar tail, and the PV pass in eight-token
// blocks, one FMA per component, original FP32 weight. Byte-identical to
// fast_gqa; widening happens per vector, never as a whole-tensor
// preconversion.
void quattro_gqa(rk_npu_attention_f16_cache& c,const uint16_t* q,int rows,int start,float* out,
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
    // Specialized microkernel: exactly four sibling heads per KV head, d=256.
    if(groups!=4 || d!=256)throw Error{RK_NPU_ERR_PARAM};
    const float f=c.cfg.softmax_scale>0 ? c.cfg.softmax_scale : 1.0f/std::sqrt(float(d));
    // Keep the controller's encoded scale, but never narrow scaled Q, scores or PV.
    const float scale=widen(half(f));
    const int ntasks=c.h()*rows;
    // Per thread: four score rows (sized by the call's causal limit), four
    // scaled-Q rows and four PV sums, all dimensioned for the four queries.
    std::vector<float> work(4*(4*size_t(start+rows)+8*size_t(d)));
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
        const size_t stride=size_t(start+rows);
        auto* base=work.data()+size_t(tid)*(4*stride+8*size_t(d));
        float* sc[4];float* sq[4];float* sm[4];
        for(int r=0;r<4;++r){
            sc[r]=base+size_t(r)*stride;
            sq[r]=base+4*stride+size_t(r)*d;
            sm[r]=base+4*stride+4*size_t(d)+size_t(r)*d;
        }
#pragma omp for schedule(static) nowait
        for(int task=0;task<ntasks;++task){
            sample();
            const int kh=task/rows, t=task%rows;
            const int len=start+t+1;   // identical causal limit for the four heads
            const auto* key=c.v10_key.data()+c.v10_offset(kh,0,d);
            const auto* value=c.v10_value.data()+c.v10_offset(kh,0,d);
            for(int r=0;r<4;++r){
                const auto* query=q+(size_t(kh*4+r)*rows+t)*d;
                for(int j=0;j<d;j+=4)vst1q_f32(sq[r]+j,vmulq_n_f32(fast_gqa_widen(query+j),scale));
            }
            // Scores: one pass over the causal range; each K vector is widened
            // once and consumed by all four heads.
            float maximum[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
            bool ok=true;
#define Q4(R) \
    a##R=vfmaq_f32(a##R,vld1q_f32(sq[R]+j),k0); \
    b##R=vfmaq_f32(b##R,vld1q_f32(sq[R]+j+4),k1); \
    e##R=vfmaq_f32(e##R,vld1q_f32(sq[R]+j+8),k2); \
    g##R=vfmaq_f32(g##R,vld1q_f32(sq[R]+j+12),k3);
            for(int u=0;u<len;++u){
                const auto* k=key+size_t(u)*d;
                const auto zero=vdupq_n_f32(0);
                float32x4_t a0=zero,b0=zero,e0=zero,g0=zero;
                float32x4_t a1=zero,b1=zero,e1=zero,g1=zero;
                float32x4_t a2=zero,b2=zero,e2=zero,g2=zero;
                float32x4_t a3=zero,b3=zero,e3=zero,g3=zero;
                for(int j=0;j<d;j+=16){
                    const auto k0=fast_gqa_widen(k+j),k1=fast_gqa_widen(k+j+4),
                               k2=fast_gqa_widen(k+j+8),k3=fast_gqa_widen(k+j+12);
                    Q4(0)Q4(1)Q4(2)Q4(3)
                }
                const float s0=vaddvq_f32(vaddq_f32(vaddq_f32(a0,b0),vaddq_f32(e0,g0)));
                const float s1=vaddvq_f32(vaddq_f32(vaddq_f32(a1,b1),vaddq_f32(e1,g1)));
                const float s2=vaddvq_f32(vaddq_f32(vaddq_f32(a2,b2),vaddq_f32(e2,g2)));
                const float s3=vaddvq_f32(vaddq_f32(vaddq_f32(a3,b3),vaddq_f32(e3,g3)));
                sc[0][u]=s0;sc[1][u]=s1;sc[2][u]=s2;sc[3][u]=s3;
                ok&=std::isfinite(s0)&&std::isfinite(s1)&&std::isfinite(s2)&&std::isfinite(s3);
                maximum[0]=std::max(maximum[0],s0);
                maximum[1]=std::max(maximum[1],s1);
                maximum[2]=std::max(maximum[2],s2);
                maximum[3]=std::max(maximum[3],s3);
            }
#undef Q4
            if(!ok){bad|=1;continue;}
            // Softmax: stock exp4 order per head, four explicit calls.
            const auto exp_mass=[&](float* s,int n,float max_score)->float{
                const auto mx=vdupq_n_f32(max_score);
                auto accum=vdupq_n_f32(0);
                int t=0;
                for(;t+4<=n;t+=4){
                    const auto w=fast_gqa_exp4(vsubq_f32(vld1q_f32(s+t),mx));
                    vst1q_f32(s+t,w);
                    accum=vaddq_f32(accum,w);
                }
                float mass=vaddvq_f32(accum);
                for(;t<n;++t){
                    s[t]=vgetq_lane_f32(fast_gqa_exp4(vdupq_n_f32(s[t]-max_score)),0);
                    mass+=s[t];
                }
                return mass;
            };
            float inv[4]={0.f,0.f,0.f,0.f};
            bool unit=true;
            const float mass0=exp_mass(sc[0],len,maximum[0]);
            if(!(mass0>0)||!std::isfinite(mass0)){bad|=1;unit=false;}else inv[0]=1.f/mass0;
            const float mass1=exp_mass(sc[1],len,maximum[1]);
            if(!(mass1>0)||!std::isfinite(mass1)){bad|=1;unit=false;}else inv[1]=1.f/mass1;
            const float mass2=exp_mass(sc[2],len,maximum[2]);
            if(!(mass2>0)||!std::isfinite(mass2)){bad|=1;unit=false;}else inv[2]=1.f/mass2;
            const float mass3=exp_mass(sc[3],len,maximum[3]);
            if(!(mass3>0)||!std::isfinite(mass3)){bad|=1;unit=false;}else inv[3]=1.f/mass3;
            if(!unit)continue;
            // PV: eight tokens per pass. Every V vector is widened once and
            // consumed by all four heads; each head keeps its own weight stream.
            for(int r=0;r<4;++r)std::fill_n(sm[r],d,0.f);
            for(int tb=0;tb<len;tb+=8){
                const int span=std::min(8,len-tb);
                const auto* v0=value+size_t(tb)*d;
#define PVLD(R) \
    a##R=vld1q_f32(sm[R]+j);b##R=vld1q_f32(sm[R]+j+4);e##R=vld1q_f32(sm[R]+j+8);g##R=vld1q_f32(sm[R]+j+12);
#define PVST(R) \
    vst1q_f32(sm[R]+j,a##R);vst1q_f32(sm[R]+j+4,b##R);vst1q_f32(sm[R]+j+8,e##R);vst1q_f32(sm[R]+j+12,g##R);
#define P4(R) \
    a##R=vfmaq_n_f32(a##R,x0,w##R); \
    b##R=vfmaq_n_f32(b##R,x1,w##R); \
    e##R=vfmaq_n_f32(e##R,x2,w##R); \
    g##R=vfmaq_n_f32(g##R,x3,w##R);
                for(int j=0;j<d;j+=16){
                    float32x4_t a0,b0,e0,g0,a1,b1,e1,g1,a2,b2,e2,g2,a3,b3,e3,g3;
                    PVLD(0)PVLD(1)PVLD(2)PVLD(3)
                    for(int i=0;i<span;++i){
                        const auto* v=v0+size_t(i)*d+j;
                        const auto x0=fast_gqa_widen(v),x1=fast_gqa_widen(v+4),
                                   x2=fast_gqa_widen(v+8),x3=fast_gqa_widen(v+12);
                        const float w0=sc[0][tb+i],w1=sc[1][tb+i],w2=sc[2][tb+i],w3=sc[3][tb+i];
                        P4(0)P4(1)P4(2)P4(3)
                    }
                    PVST(0)PVST(1)PVST(2)PVST(3)
                }
#undef PVLD
#undef PVST
#undef P4
            }
            for(int r=0;r<4;++r){
                auto* output=out+(size_t(kh*4+r)*rows+t)*d;
                for(int j=0;j<d;j+=4)vst1q_f32(output+j,vmulq_n_f32(vld1q_f32(sm[r]+j),inv[r]));
                for(int j=0;j<d;++j)bad|=!std::isfinite(output[j]);
            }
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