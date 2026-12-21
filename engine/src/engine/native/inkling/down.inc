// SPDX-License-Identifier: AGPL-3.0-only
// GGML ARM NVFP4 lane order and group factors, see NOTICE.
struct Down {
    static constexpr int K=1152, B=18, R=8, tile=64;
    static_assert(H%tile==0);
    struct Packed {
        int8x16_t lo[2],hi[2];
        float32x4_t d;
    };
    struct Group { int expert, n, row[R]; };
    Packed a[128*8][B];
    Group groups[128*8];
    int count=0;
    unsigned visits=0;
    T w,scale;
    float factors[256];
    std::atomic<int> next{0};
    Down(){
        for(int i=0;i<256;i++){
            int e=(i>>3)&15,m=i&7;
            factors[i]=i==127?0.f:std::ldexp(float(e?8+m:m),e?e-11:-10);
        }
    }
    static void prepare(T dst,const ggml_tensor *ids,const ggml_tensor *x,int ith,int nth,void *ctx){
        auto &op=*static_cast<Down*>(ctx);
        int n=ggml_nelements(ids);
        if(ith==0){
            memcpy(dst->data,ids->data,n*4);
            auto id=static_cast<const int32_t*>(ids->data);
            int open[128]{};
            op.count=0;
            op.next.store(0,std::memory_order_relaxed);
            for(int i=0;i<n;++i){
                int e=id[i];
                GGML_ASSERT(unsigned(e)<128);
                if(!open[e]){
                    op.groups[op.count]={e,0,{}};
                    open[e]=++op.count;
                }
                auto &g=op.groups[open[e]-1];
                g.row[g.n++]=i;
                if(g.n==R)open[e]=0;
            }
        }
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for(int r=ith;r<n;r+=nth){
            block_q8_0 q[B*2];
            quant(static_cast<const float*>(x->data)+r*K,q,K);
            for(int b=0;b<B;++b){
                auto &p=op.a[r][b];
                for(int i=0;i<2;++i){
                    auto &z=q[2*b+i];
                    p.lo[i]=vcombine_s8(vld1_s8(z.qs),vld1_s8(z.qs+16));
                    p.hi[i]=vcombine_s8(vld1_s8(z.qs+8),vld1_s8(z.qs+24));
                    p.d[2*i]=p.d[2*i+1]=ggml_fp16_to_fp32(z.d);
                }
            }
        }
    }
#ifdef INKLING_TOKEN
    bool fast=false;
    unsigned singles=0;
    // The 18 blocks keep the same FP32 order across six unrolled iterations.
    void single(const Group &g,int col,float *out)const{
        auto base=static_cast<const char*>(w->data)+g.expert*w->nb[2];
        float factor=scale?static_cast<const float*>(scale->data)[g.expert]:1.f;
        auto grid=vld1q_s8(kvalues_mxfp4);
        const Packed *input=a[g.row[0]];
        for(int j=col;j<col+tile;++j){
            auto blocks=reinterpret_cast<const block_nvfp4*>(base+j*w->nb[1]);
            float32x4_t sum{};
            #pragma GCC unroll 3
            for(int b=0;b<B;++b){
                auto &z=blocks[b];
                float32x4_t f{factors[z.d[0]],factors[z.d[1]],factors[z.d[2]],factors[z.d[3]]};
                int8x16_t lo[2],hi[2];
                for(int k=0;k<2;k++){
                    auto v=vld1q_u8(z.qs+16*k);
                    lo[k]=vqtbl1q_s8(grid,vandq_u8(v,vdupq_n_u8(15)));
                    hi[k]=vqtbl1q_s8(grid,vshrq_n_u8(v,4));
                }
                {
                    auto &p=input[b];
                    int32x4_t part[2];
                    for(int k=0;k<2;k++){
                        auto d=vdotq_s32(vdupq_n_s32(0),lo[k],p.lo[k]);
                        part[k]=vdotq_s32(d,hi[k],p.hi[k]);
                    }
                    auto dot=vcvtq_f32_s32(vpaddq_s32(part[0],part[1]));
                    sum=vfmaq_f32(sum,dot,vmulq_f32(f,p.d));
                }
            }
            out[g.row[0]*H+j]=vaddvq_f32(sum)*factor;
        }
    }
#endif
    template<int N> void compute(const Group &g,int col,float *out)const{
        auto base=static_cast<const char*>(w->data)+g.expert*w->nb[2];
        float factor=scale?static_cast<const float*>(scale->data)[g.expert]:1.f;
        auto grid=vld1q_s8(kvalues_mxfp4);
        const Packed *input[N];
        for(int r=0;r<N;r++)input[r]=a[g.row[r]];
        for(int j=col;j<col+tile;++j){
            auto blocks=reinterpret_cast<const block_nvfp4*>(base+j*w->nb[1]);
            float32x4_t sums[N]{};
            for(int b=0;b<B;++b){
                auto &z=blocks[b];
                float32x4_t f{factors[z.d[0]],factors[z.d[1]],factors[z.d[2]],factors[z.d[3]]};
                int8x16_t lo[2],hi[2];
                for(int k=0;k<2;k++){
                    auto v=vld1q_u8(z.qs+16*k);
                    lo[k]=vqtbl1q_s8(grid,vandq_u8(v,vdupq_n_u8(15)));
                    hi[k]=vqtbl1q_s8(grid,vshrq_n_u8(v,4));
                }
                for(int r=0;r<N;++r){
                    auto &p=input[r][b];
                    int32x4_t part[2];
                    for(int k=0;k<2;k++){
                        auto d=vdotq_s32(vdupq_n_s32(0),lo[k],p.lo[k]);
                        part[k]=vdotq_s32(d,hi[k],p.hi[k]);
                    }
                    auto dot=vcvtq_f32_s32(vpaddq_s32(part[0],part[1]));
                    sums[r]=vfmaq_f32(sums[r],dot,vmulq_f32(f,p.d));
                }
            }
            for(int r=0;r<N;++r)out[g.row[r]*H+j]=vaddvq_f32(sums[r])*factor;
        }
    }
    static void run(T dst,const ggml_tensor *,const ggml_tensor *,int,int,void *ctx){
        auto &op=*static_cast<Down*>(ctx);
        auto out=static_cast<float*>(dst->data);
        for(;;){
            int pos=op.next.fetch_add(tile,std::memory_order_relaxed);
            if(pos>=op.count*H)return;
            auto &g=op.groups[pos/H];
#ifdef INKLING_TOKEN
            if(op.fast && op.count==8 && g.n==1){
                op.single(g,pos%H,out);
                continue;
            }
#endif
            switch(g.n){
                case 1:op.compute<1>(g,pos%H,out);break;
                case 2:op.compute<2>(g,pos%H,out);break;
                case 3:op.compute<3>(g,pos%H,out);break;
                case 4:op.compute<4>(g,pos%H,out);break;
                case 5:op.compute<5>(g,pos%H,out);break;
                case 6:op.compute<6>(g,pos%H,out);break;
                case 7:op.compute<7>(g,pos%H,out);break;
                case 8:op.compute<8>(g,pos%H,out);break;
                default:GGML_ABORT("invalid group");
            }
        }
    }
    T apply(ggml_context *c,T weight,T x,T ids,T sc){
        int n=ids->ne[1];
        require((n==1 || n>=127) && n<=128 && ids->type==GGML_TYPE_I32 && ids->ne[0]==8 &&
                ggml_nelements(ids)==8*n && x->type==GGML_TYPE_F32 && x->ne[0]==K &&
                x->ne[1]==8 && x->ne[2]==n && x->ne[3]==1 && ggml_is_contiguous(x) &&
                weight->ne[0]==K && weight->ne[1]==H && weight->ne[2]==128 &&
                ggml_is_contiguous(weight) && (!sc || (sc->type==GGML_TYPE_F32 &&
                ggml_is_contiguous(sc) && ggml_nelements(sc)==128)),"down layout");
#ifdef INKLING_TOKEN
        if(n==1 && fast)++singles;
#endif
        ++visits;
        w=weight;scale=sc;
        auto ready=ggml_map_custom2(c,ggml_cont(c,ids),x,prepare,GGML_N_TASKS_MAX,this);
        auto output=ggml_new_tensor_3d(c,GGML_TYPE_F32,H,8,n);
        return ggml_map_custom2_inplace(c,output,ready,run,GGML_N_TASKS_MAX,this);
    }
};
