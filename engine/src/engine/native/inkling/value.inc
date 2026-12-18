// SPDX-License-Identifier: AGPL-3.0-only
// Q8_0 lane order follows GGML ARM. See NOTICE.
constexpr int G=72,N=1024,P=1152,A=3072;
void affinity(){
    cpu_set_t set;
    require(sched_getaffinity(0,sizeof(set),&set)==0,"affinity");
    for(int i=0;i<CPU_SETSIZE;i++)require(!CPU_ISSET(i,&set)||(i>=4&&i<=7),"A76 only");
}
struct Rocket {
    void *ctx=nullptr,*weights=nullptr;
    std::vector<int8_t> x=std::vector<int8_t>(4*H);
    std::vector<int32_t> raw=std::vector<int32_t>(4*P*G);
    Vec scales=Vec(N*G);
    Rocket(bool live,const block_q8_0 *w){
        std::vector<int8_t> b(P*H);
        for(int j=0;j<N;j++)for(int g=0;g<G;g++){
            memcpy(&b[j*H+32*g],w[j*G+g].qs,32);
            scales[j*G+g]=ggml_fp16_to_fp32(w[j*G+g].d);
        }
        if(live){
            ctx=g1w8_rocket_i8_ctx_create(3);require(ctx,"ctx");
            weights=g1w8_rocket_i8_weights_pack_gw(ctx,4,H,P,b.data(),32);
            require(weights,"weights");
        }
    }
    ~Rocket(){
        if(weights)g1w8_rocket_i8_weights_free(ctx,weights);
        if(ctx)g1w8_rocket_i8_ctx_free(ctx);
    }
    void run(const block_q8_0 *q,const block_q8_0 *w,float *out){
        affinity();
        float d[G];
        for(int g=0;g<G;g++){
            d[g]=ggml_fp16_to_fp32(q[g].d);
            for(int k=0;k<32;k++)x[(k/4%4)*H+32*g+k]=q[g].qs[k];
        }
        if(ctx)require(!g1w8_planes(ctx,x.data(),raw.data(),weights),"planes");
        else for(int g=0;g<G;g++)for(int j=0;j<N;j++){
            auto a=q[g].qs,b=w[j*G+g].qs;
            auto p=vdotq_s32(vdupq_n_s32(0),vld1q_s8(a),vld1q_s8(b));
            p=vdotq_s32(p,vld1q_s8(a+16),vld1q_s8(b+16));
            for(int l=0;l<4;l++)raw[(4*g+l)*P+j]=p[l];
        }
        for(int j=0;j<N;j++){
            float32x4_t acc[2]{};
            for(int g=0;g<G;g++){
                auto v=raw.data()+4*g*P+j;
                int32x4_t lanes{v[0],v[P],v[2*P],v[3*P]};
                acc[g%2]=vmlaq_n_f32(acc[g%2],vcvtq_f32_s32(lanes),d[g]*scales[j*G+g]);
            }
            out[j]=vaddvq_f32(acc[0])+vaddvq_f32(acc[1]);
        }
    }
};
struct PairKV {
    const block_q8_0 *key,*value;
    Rocket accelerator;
    unsigned completed=0;
    std::exception_ptr error;
    PairKV(bool live,T k,T v):key(blocks(k)),value(blocks(v)),accelerator(live,value){}
    static const block_q8_0* blocks(T w){
        require(w && w->type==GGML_TYPE_Q8_0 && w->ne[0]==H &&
                ggml_nelements(w)==H*N && ggml_is_contiguous(w),"KV shape");
        return static_cast<const block_q8_0*>(w->data);
    }
    static void run(T dst,const ggml_tensor *,const ggml_tensor *x,int ith,int nth,void *opaque){
        auto &op=*static_cast<PairKV*>(opaque);
        GGML_ASSERT(nth==4);
        block_q8_0 q[G];
        auto trait=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        trait->from_float(static_cast<const float*>(x->data),q,H);
        auto y=static_cast<float*>(dst->data);
        if(ith==0){
            try{op.accelerator.run(q,op.value,y+N);++op.completed;}
            catch(...){op.error=std::current_exception();std::fill_n(y+N,N,0.f);}
        }else{
            int lo=(ith-1)*N/3,hi=ith*N/3;
            for(int j=lo;j<hi;++j)trait->vec_dot(H,y+j,0,op.key+j*G,0,q,0,1);
        }
    }
};
