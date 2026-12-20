// SPDX-License-Identifier: AGPL-3.0-only
// Fixed IQ3_XXS gate/up. No re-quantization of weights or activations.
extern "C" int ink_fit(int,int);
extern "C" void ink_reduce(int,int,int,const int32_t *);
namespace {
constexpr int span=256, blocks=9, stripe=768;
static_assert(blocks*span==H && stripe*3==H);
static_assert(128*31*31*128 < (1<<24)); // exact even and odd chains
void reduce_digits(Projection &a,int first,int count,const int32_t *src){
    const int base=start_group/8;
    for(int j=first;j<first+stripe;j+=4){
        for(int i=0;i<M;i++){
            int pos=i*H+j;
            auto sum=base?vld1q_f32(&a.result[pos]):vdupq_n_f32(0);
            for(int u=0;u<count;u+=2){
                int b=base+u/2;
                auto lo=src+(u*stripe+j-first)*P+i*4;
                auto q=vaddq_s32(vld1q_s32(lo),vshlq_n_s32(vld1q_s32(lo+stripe*P),4));
                auto scale=vmulq_n_f32(vld1q_f32(&a.block[b*H+j]),a.t.act[i*groups+8*b]);
                sum=vfmaq_f32(sum,vcvtq_f32_s32(q),scale);
            }
            if(base+count/2==blocks)sum=vmulq_n_f32(vmulq_n_f32(sum,0.5f),a.ref.factor);
            vst1q_f32(&a.result[pos],sum);
        }
    }
}

struct Fold {
    const int batch,k;
    Device dev;
    std::vector<int8_t> x,w;
    std::vector<int32_t> cube;
    Fold(int n,Projection &a,bool live):batch(n),k(n*2*span),x(P*k),
        w(live?H*k:blocks*2*span*H),cube(live?0:plane*2*n){
        if(live){
            dev.ctx=g1w8_rocket_i8_ctx_create(3);
            require(dev.ctx,"digit context");
        }
        for(int base=0;base<blocks;base+=batch){
            auto weights=w.data()+(live?0:base*2*span*H);
            for(int j=0;j<H;j++)for(int b=0;b<batch;b++){
                auto lo=weights+j*k+b*2*span;
                for(int u=0;u<8;u++){
                    int g=(base+b)*8+u;
                    float sub=a.scales[g*H+j];
                    int odd=int(2*sub);
                    require(odd>=1 && odd<=31 && (odd&1) && odd==2*sub,"subscale");
                    for(int t=0;t<width;t++){
                        int v=a.t.w[(g*H+j)*width+t];
                        require(v%2==0 && std::abs(v)<=62,"grid");
                        int z=(v/2)*odd;
                        int index=u*width+t;
                        lo[index]=int8_t(z%16);
                        lo[index+span]=int8_t(z/16);
                        require(lo[index]+16*lo[index+span]==z,"digit split");
                    }
                }
            }
            if(live){
                dev.packs[base]=g1w8_rocket_i8_weights_pack_gw(dev.ctx,P,k,H,weights,span);
                require(dev.packs[base],"digit bank");
            }
        }
        if(live)std::vector<int8_t>().swap(w);
    }
    void simulate(int base){
        auto weights=w.data()+base*2*span*H;
#pragma omp parallel for num_threads(3)
        for(int r=0;r<3;r++){
            auto dst=cube.data()+r*2*batch*stripe*P;
            for(int u=0;u<2*batch;u++)for(int j=0;j<stripe;j++)for(int i=0;i<M;i++){
                auto a=&x[i*k+u*span];
                auto b=weights+(r*stripe+j)*k+u*span;
                int32x4_t dot{};
                for(int q=0;q<span;q+=16)
                    dot=vdotq_s32(dot,vld1q_s8(a+q),vld1q_s8(b+q));
                dst[(u*stripe+j/4*4)*P+4*i+j%4]=vaddvq_s32(dot);
            }
            ink_reduce(r,r*stripe,2*batch,dst);
        }
    }
    const float *run(Projection &a,bool live,int32_t *scratch,bool prepared=false){
        if(!prepared){
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<M;i++)a.t.activation((float*)a.ref.x->data+i*H,i);
        }
        for(int base=0;base<blocks;base+=batch){
            start_group=8*base;
            for(int i=0;i<M;i++)for(int b=0;b<batch;b++){
                auto row=&x[i*k+b*2*span];
                for(int u=0;u<8;u++)
                    memcpy(row+u*width,&a.t.a[(((base+b)*8+u)*P+i)*width],width);
                memcpy(row+span,row,span);
            }
            if(live)require(!ink_planes(dev.ctx,2*batch,x.data(),scratch,dev.packs[base],1),"accumulate");
            else simulate(base);
        }
        return a.result.data();
    }
};
}
