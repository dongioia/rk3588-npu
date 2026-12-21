// SPDX-License-Identifier: AGPL-3.0-only
// Single loaded GGUF, serial graphs. Only gate/up shares an activation.
#include <arm_neon.h>
#include <map>
struct Panel {
    int8_t code[4][32];
    float scale[4];
};
struct Resident {
    std::unique_ptr<IntegerQueue> queue;
    std::map<std::pair<const void*,const void*>,unsigned> slots;
};
static std::map<int,Resident> banks;
static std::map<const void*,std::vector<Panel>> panels;
static Panel *packed[2];
static IntegerQueue *active;
static block_q8_0 input[32];
static float factors[32];
static unsigned jobs,uploads;
static bool disabled,reject;
static int mode_id;
static void panel_dot(const Panel *w,float *out,int blocks){
    float32x4_t sums[2][4]{};
    for(int g=0;g<blocks;g+=2){
        for(int p=0;p<2;p++){
            auto &a=input[g+p];
            auto &b=w[g+p];
            auto lo=vld1q_s8(a.qs),hi=vld1q_s8(a.qs+16);
            auto scales=vmulq_n_f32(vld1q_f32(b.scale),factors[g+p]);
            #pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto dot=vdotq_s32(vdupq_n_s32(0),vld1q_s8(b.code[j]),lo);
                dot=vdotq_s32(dot,vld1q_s8(b.code[j]+16),hi);
                sums[p][j]=vaddq_f32(sums[p][j],vmulq_n_f32(vcvtq_f32_s32(dot),scales[j]));
            }
        }
    }
    for(int j=0;j<4;j++)out[j]=vaddvq_f32(sums[0][j])+vaddvq_f32(sums[1][j]);
}
static int split(int phase,Tensor a,Tensor b,const void *x,float *left,float *right){
    int k=a->ne[0],n=a->ne[1],blocks=k/32;
    int cut=mode_id==1||mode_id==7?0:mode_id==8?n/2:n;
    auto traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if(phase<0){
        if(disabled || a->type!=GGML_TYPE_Q8_0 || b->type!=a->type ||
           b->ne[0]!=k || b->ne[1]!=n || n%128 || blocks>32 || blocks%2)return 0;
        try {
            ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(static_cast<const float*>(x),input,k);
            if(mode_id==7){
                for(int g=0;g<blocks;++g)factors[g]=ggml_fp16_to_fp32(input[g].d);
                for(int side=0;side<2;side++){
                    auto t=side?b:a;
                    auto &v=panels[t->data];
                    if(v.empty()){
                        v.resize(n/4*blocks);
                        auto base=static_cast<const block_q8_0*>(t->data);
                        for(int j=0;j<n;j++)for(int g=0;g<blocks;g++){
                            auto &p=v[j/4*blocks+g];
                            auto &q=base[j*blocks+g];
                            memcpy(p.code[j%4],q.qs,32);
                            p.scale[j%4]=ggml_fp16_to_fp32(q.d);
                        }
                        uploads++;
                    }
                    packed[side]=v.data();
                }
            }
            if(!cut)return 1;
            auto &bank=banks[cut];
            int layers=k==576?30:k==960?32:24;
            int padded=(blocks+7)&~7;
            if(!bank.queue)bank.queue=std::make_unique<IntegerQueue>(1,cut,padded,layers,3);
            active=bank.queue.get();
            auto &slot=bank.slots[{a->data,b->data}];
            if(!slot){
                if(bank.slots.size()>unsigned(layers))throw std::runtime_error("slots");
                slot=bank.slots.size();
                auto dst=active->weight(slot);
                memset(dst,0,size_t(cut)*padded*34);
                auto w=static_cast<const block_q8_0*>(a->data);
                for(int j=0;j<cut;j++)for(int g=0;g<blocks;g++){
                    auto &q=w[j*blocks+g];
                    for(int h=0;h<2;h++)memcpy(dst+4*((2*g+h)*cut+j),q.qs+16*h,16);
                    auto d=dst+4*((2*padded+g/8)*cut+j);
                    memcpy(reinterpret_cast<char*>(d)+2*(g%8),&q.d,2);
                }
                uploads++;
            }
            active->cmd=active->recorded[slot];
            auto dst=static_cast<int*>(active->ptr[0]);
            for(int g=0;g<blocks;++g){
                memcpy(dst+9*g,input[g].qs,32);
                float s=ggml_fp16_to_fp32(input[g].d);
                memcpy(dst+9*g+8,&s,4);
            }
            memset(dst+9*blocks,0,(padded-blocks)*36);
            active->submit_work();
            return 1;
        }catch(const std::exception &){disabled=true;return 0;}
    }
    int workers=two_workers?3:4,id=phase-(two_workers?1:0);
    if(id>=0){
        int begin=cut+(2*n-cut)*id/workers,end=cut+(2*n-cut)*(id+1)/workers;
        for(int j=begin;j<end;){
            int side=j>=n,r=j-side*n;
            auto y=(side?right:left)+r;
            if(mode_id==7){
                panel_dot(packed[side]+r/4*blocks,y,blocks);
                j+=4;
            }else{
                auto w=static_cast<const block_q8_0*>((side?b:a)->data);
                traits->vec_dot(k,y,0,w+r*blocks,0,input,0,1);
                ++j;
            }
        }
    }
    int ok=1;
    if(!phase){
        if(cut){
            try {active->finish_work();}
            catch(const std::exception &){disabled=true;ok=0;}
            if(ok && reject){disabled=true;ok=0;}
            if(ok)memcpy(left,active->ptr[2],cut*4);
        }
        jobs++;
    }
    if(two_workers)pthread_barrier_wait(&park);
    return ok;
}
