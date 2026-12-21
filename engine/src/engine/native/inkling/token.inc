// SPDX-License-Identifier: AGPL-3.0-only
// One Q8_K activation, eight IQ2_S or IQ3_XXS experts. See NOTICE for the GGML formats.
struct TokenGate {
    bool enabled=false;
    unsigned visits=0;
    T w=nullptr,scale=nullptr;
    alignas(64) block_q8_K input[H/256];

    alignas(64) int8_t sign[128][8];
    TokenGate(){
        for(int i=0;i<128;i++)for(int j=0;j<8;j++)
            sign[i][j]=(ksigns_iq2xs[i]&(1<<j))?-1:1;
    }
    // Reduce four group dots at once, then add even and odd groups in GGML order.
    float three(const block_iq3_xxs *w,const block_q8_K *a)const{
        float sum=0;
        for(int b=0;b<H/256;b++){
            const auto &q=w[b];
            float32x2_t totals=vdup_n_f32(0);
            for(int i=0;i<8;i+=4){
                uint32x4_t md;
                memcpy(&md,q.qs+64+i*4,16);
                int32x4_t dots[4];
                for(int u=0;u<4;u++){
                    const auto *idx=q.qs+8*(i+u);
                    const auto *act=a[b].qs+32*(i+u);
                    uint32_t m=md[u];
                    auto v=vdupq_n_s32(0);
                    for(int k=0;k<2;k++){
                        auto p=idx+4*k;
                        uint32x4_t codes={iq3xxs_grid[p[0]],iq3xxs_grid[p[1]],
                                          iq3xxs_grid[p[2]],iq3xxs_grid[p[3]]};
                        auto lo=vld1_s8(sign[(m>>(14*k))&127]);
                        auto hi=vld1_s8(sign[(m>>(14*k+7))&127]);
                        auto x=vmulq_s8(vreinterpretq_s8_u32(codes),vcombine_s8(lo,hi));
                        v=vdotq_s32(v,x,vld1q_s8(act+16*k));
                    }
                    dots[u]=v;
                }
                auto lanes=vpaddq_s32(vpaddq_s32(dots[0],dots[1]),vpaddq_s32(dots[2],dots[3]));
                auto scales=vaddq_f32(vdupq_n_f32(.5f),vcvtq_f32_u32(vshrq_n_u32(md,28)));
                auto scaled=vmulq_f32(scales,vcvtq_f32_s32(lanes));
                totals=vadd_f32(totals,vget_low_f32(scaled));
                totals=vadd_f32(totals,vget_high_f32(scaled));
            }
            float d=ggml_fp16_to_fp32(q.d)*a[b].d;
            sum=std::fma(d,vaddv_f32(totals),sum);
        }
        return sum*.5f;
    }
    // Keep signed subgroups in INT32 until the 256-element block boundary.
    static float dot(const block_iq2_s *weights,const block_q8_K *a){
        float sum=0;
        for(int b=0;b<H/256;b++){
            const auto &q=weights[b];
            int32x4_t acc=vdupq_n_s32(0);
            auto sc=vld1_u8(q.scales);
            auto bytes=vzip1q_u8(vcombine_u8(sc,sc),vcombine_u8(vshr_n_u8(sc,4),sc));
            auto factors=vaddq_u8(vdupq_n_u8(1),vshlq_n_u8(vandq_u8(bytes,vdupq_n_u8(15)),1));
            for(int i=0;i<4;i++){
                auto signs=vcombine_u8(vld1_u8(q.qs+32+8*i),vdup_n_u8(0));
                int32x4_t dots[4];
                for(int j=0;j<4;j++){
                    int k=4*i+j;
                    int h=q.qh[k/2]>>((k%2)*4);
                    const auto *idx=q.qs+2*k;
                    auto lo=iq2s_grid[idx[0]+((h&3)<<8)];
                    auto hi=iq2s_grid[idx[1]+((h&12)<<6)];
                    auto v=vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo),vcreate_u64(hi)));
                    auto bits=vqtbl1q_u8(signs,vreinterpretq_u8_u64(
                        uint64x2_t{2*j*0x0101010101010101ULL,(2*j+1)*0x0101010101010101ULL}));
                    auto mask=vreinterpretq_s8_u8(vtstq_u8(bits,
                        vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL))));
                    v=vsubq_s8(veorq_s8(v,mask),mask);
                    dots[j]=vdotq_s32(vdupq_n_s32(0),v,vld1q_s8(a[b].qs+16*k));
                }
                auto lanes=vpaddq_s32(vpaddq_s32(dots[0],dots[1]),vpaddq_s32(dots[2],dots[3]));
                auto half=vmovl_u8(vget_low_u8(factors));
                auto mult=vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(half)));
                acc=vmlaq_s32(acc,lanes,mult);
                factors=vextq_u8(factors,factors,4);
            }
            float d=ggml_fp16_to_fp32(q.d)*a[b].d;
            sum=std::fma(d,float(vaddvq_s32(acc)),sum);
        }
        return sum*0.125f;
    }
    static void prepare(T dst,const ggml_tensor *ids,const ggml_tensor *x,int,int,void *arg){
        auto &g=*static_cast<TokenGate*>(arg);
        memcpy(dst->data,ids->data,8*sizeof(int32_t));
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(
            static_cast<const float*>(x->data),g.input,H);
    }
    static void run(T dst,const ggml_tensor *,const ggml_tensor *ids,int ith,int nth,void *arg){
        auto &g=*static_cast<TokenGate*>(arg);
        auto out=static_cast<float*>(dst->data);
        for(int i=0;i<8;i++){
            int e=static_cast<const int32_t*>(ids->data)[i];
            GGML_ASSERT(unsigned(e)<128);
            auto base=static_cast<const char*>(g.w->data)+e*g.w->nb[2];
            float factor=g.scale?static_cast<const float*>(g.scale->data)[e]:1.f;
            if(g.w->type==GGML_TYPE_IQ3_XXS){
                for(int j=H*ith/nth;j<H*(ith+1)/nth;j++){
                    auto w=reinterpret_cast<const block_iq3_xxs*>(base+j*g.w->nb[1]);
                    out[i*H+j]=g.three(w,g.input)*factor;
                }
                continue;
            }
            for(int j=H*ith/nth;j<H*(ith+1)/nth;j++){
                auto w=reinterpret_cast<const block_iq2_s*>(base+j*g.w->nb[1]);
                out[i*H+j]=dot(w,g.input)*factor;
            }
        }
    }
    T apply(ggml_context *c,T weight,T x,T ids,T sc){
        if(!enabled || (weight->type!=GGML_TYPE_IQ2_S && weight->type!=GGML_TYPE_IQ3_XXS) || weight->ne[0]!=H ||
           weight->ne[1]!=H || weight->ne[2]!=128 || weight->ne[3]!=1 ||
           !ggml_is_contiguous(weight) || x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
           x->ne[0]!=H || ggml_nelements(x)!=H || ids->type!=GGML_TYPE_I32 ||
           ids->ne[0]!=8 || ggml_nelements(ids)!=8 ||
           (sc && (sc->type!=GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc)!=128)))
            return nullptr;
        w=weight;scale=sc;++visits;
        auto ready=ggml_map_custom2(c,ggml_cont(c,ids),x,prepare,1,this);
        auto output=ggml_new_tensor_3d(c,GGML_TYPE_F32,H,8,1);
        return ggml_map_custom2_inplace(c,output,ready,run,GGML_N_TASKS_MAX,this);
    }
};
