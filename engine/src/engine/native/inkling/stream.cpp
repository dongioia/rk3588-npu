// SPDX-License-Identifier: AGPL-3.0-only
// One routed expert. See NOTICE for the GGML formats and ARM reductions.
#include "ggml-cpu.h"
#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef INKLING_ROCKET
extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void* g1w8_rocket_i8_weights_pack(void*,int,int,int,const int8_t*);
void g1w8_rocket_i8_weights_free(void*,void*);
size_t g1w8_rocket_i8_weights_bytes(const void*);
int g1w8_rocket_matmul_int8_prepacked(void*,int,int,int,const int8_t*,int32_t*,void*);
void g1w8_ledger(uint64_t*);
}
#endif
namespace {
using Vec=std::vector<float>;
using Clock=std::chrono::steady_clock;
constexpr int H=2304, M=109, P=112, groups=72, width=32, plane=P*H;
void require(bool ok,const char *msg) { if(!ok) throw std::runtime_error(msg); }
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
#include "tiles.inc"

struct Reference {
    int M;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({32u<<20,nullptr,false}),ggml_free};
    ggml_cgraph *graph=nullptr;
    ggml_tensor *w=nullptr,*x=nullptr,*y=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> scratch;
    Vec expected=Vec(M*H);
    float factor=1;
#ifdef INK_GRAPH8
    Reference(const void *src,float scale,int rows):M(rows),factor(scale){
        require(ctx && src && std::isfinite(scale),"resident expert");
        w=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_IQ3_XXS,H,H);
        x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,H,M);
        memcpy(w->data,src,ggml_nbytes(w));
    }
#endif
    Reference(bool down,const char *path,int rows=109,int workers=4):M(rows) {
        auto c=ctx.get();
        require(c,"GGML context");
        int k=down?1152:H;
        w=ggml_new_tensor_2d(c,down?GGML_TYPE_NVFP4:GGML_TYPE_IQ3_XXS,k,H);
        x=ggml_new_tensor_2d(c,GGML_TYPE_F32,k,M);
        std::ifstream in(path,std::ios::binary);
        in.read(reinterpret_cast<char*>(&factor),4);
        in.read(static_cast<char*>(w->data),ggml_nbytes(w));
        in.read(static_cast<char*>(x->data),ggml_nbytes(x));
        in.read(reinterpret_cast<char*>(expected.data()),expected.size()*4);
        require(in && in.peek()==EOF && std::isfinite(factor),"fixture");
        auto scale=ggml_new_tensor_1d(c,GGML_TYPE_F32,1);
        *static_cast<float*>(scale->data)=factor;
        // The routed rows all belong to the same (local index zero) expert.
        auto ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,1,M);
        memset(ids->data,0,ggml_nbytes(ids));
        y=ggml_mul_mat_id_ext(c,w,ggml_reshape_3d(c,x,k,1,M),ids,
                              down || factor!=1.f ? scale : nullptr,nullptr);
        graph=ggml_new_graph(c);
        ggml_build_forward_expand(graph,y);
        plan=ggml_graph_plan(graph,workers,nullptr);
        scratch.resize(plan.work_size);
        plan.work_data=scratch.data();
    }
    const float *run(){
        require(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"GGML compute");
        return static_cast<const float*>(y->data);
    }
};
struct Device {
#ifdef INKLING_ROCKET
    void *ctx=nullptr;
    std::array<void*,groups> packs{};
    ~Device(){
        for(auto p:packs)if(p)g1w8_rocket_i8_weights_free(ctx,p);
        if(ctx)g1w8_rocket_i8_ctx_free(ctx);
    }
    void prepare(const Tiles &t){
        auto start=Clock::now();
        ctx=g1w8_rocket_i8_ctx_create(3);
        require(ctx,"context");
        size_t bytes=0;
        for(int g=0;g<groups;++g){
            packs[g]=g1w8_rocket_i8_weights_pack(ctx,P,width,H,&t.w[g*H*width]);
            require(packs[g],"resident weights");
            bytes+=g1w8_rocket_i8_weights_bytes(packs[g]);
        }
        std::cout<<"resident "<<bytes<<" "<<ms(start)<<std::endl;
    }
    void submit(int g,const int8_t *a,int32_t *dst){
        require(!g1w8_rocket_matmul_int8_prepacked(ctx,P,width,H,a,dst,packs[g]),"submit");
    }
#else
    void prepare(const Tiles &){require(false,"build with INKLING_ROCKET");}
    void submit(int,const int8_t*,int32_t*){require(false,"no device");}
#endif
};

// All paths use the same FP32 order. Deferred mode retains every integer
// plane. Streaming mode recycles one complete GGML superblock at a time.
struct Projection {
    Reference &ref;
    bool down;
    int chunk;
    Tiles t;
    Vec scales=Vec(groups*H), block=Vec(9*H);
    Vec result=Vec(M*H), lanes;
    Device device;
    Projection(Reference &r,bool d,bool rocket):ref(r),down(d),chunk(d?4:8),t(d,P),
        lanes(d?4*M*H:0) {
        auto start=Clock::now();
        for(int j=0;j<H;++j){
            t.weights(static_cast<const char*>(ref.w->data)+ref.w->nb[1]*j,j);
            for(int g=0;g<groups;++g)scales[g*H+j]=t.sub[j*groups+g];
            if(!d)for(int b=0;b<9;++b)block[b*H+j]=t.block[j*9+b];
        }
        std::cout<<"expand_ms "<<ms(start)<<std::endl;
        if(rocket)device.prepare(t);
    }

    void consume(const int32_t *src,int g){
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<M;++i){
            auto a=&t.act[i*groups+g];
            const bool last=g+chunk==groups;
            for(int j=0;j<H;j+=4){
                int pos=i*H+j;
                auto dot=[&](int u){return vcvtq_f32_s32(vld1q_s32(src+u*plane+pos));};
                auto sc=[&](int u){return vld1q_f32(&scales[(g+u)*H+j]);};
                float32x4_t sum;
                if(down) {
                    float32x4_t acc[4];
                    for(int u=0;u<4;++u){
                        auto ptr=&lanes[u*M*H+pos];
                        auto prev=g?vld1q_f32(ptr):vdupq_n_f32(0);
                        acc[u]=vfmaq_f32(prev,dot(u),vmulq_n_f32(sc(u),a[u]));
                        if(!last)vst1q_f32(ptr,acc[u]);
                    }
                    if(!last) continue;
                    sum=vaddq_f32(vaddq_f32(acc[0],acc[1]),vaddq_f32(acc[2],acc[3]));
                } else {
                    auto even=vdupq_n_f32(0),odd=even;
                    for(int u=0;u<8;u+=2){
                        even=vfmaq_f32(even,dot(u),sc(u));
                        odd=vfmaq_f32(odd,dot(u+1),sc(u+1));
                    }
                    auto prev=g?vld1q_f32(&result[pos]):vdupq_n_f32(0);
                    auto d=vmulq_n_f32(vld1q_f32(&block[g/8*H+j]),a[0]);
                    sum=vfmaq_f32(prev,vaddq_f32(even,odd),d);
                    if(last)sum=vmulq_n_f32(sum,0.5f);
                }
                if(last)sum=vmulq_n_f32(sum,ref.factor);
                vst1q_f32(&result[pos],sum);
            }
        }
    }
#include "fused.inc"
    const float *run(bool rocket,bool stream,int32_t *buffer,bool direct){
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<M;++i)t.activation(static_cast<float*>(ref.x->data)+i*t.k,i);
        if(direct){
            if(down)fused<true>(); else fused<false>();
            return result.data();
        }
        for(int first=0;first<groups;first+=chunk){
            auto *dst=buffer+(stream?0:first*plane);
            if(rocket){
                for(int u=0;u<chunk;++u)
                    device.submit(first+u,&t.a[(first+u)*P*width],dst+u*plane);
            }else{
#pragma omp parallel for num_threads(4) schedule(static)
                for(int row=0;row<chunk*M;++row){
                    int u=row/M,i=row%M,g=first+u;
                    auto x=&t.a[(g*P+i)*width];
                    auto x0=vld1q_s8(x),x1=vld1q_s8(x+16);
                    for(int j=0;j<H;++j){
                        auto y=&t.w[(g*H+j)*width];
                        auto s=vdotq_s32(vdupq_n_s32(0),x0,vld1q_s8(y));
                        dst[u*plane+i*H+j]=vaddvq_s32(vdotq_s32(s,x1,vld1q_s8(y+16)));
                    }
                }
            }
            if(stream)consume(dst,first);
        }
        if(!stream)for(int g=0;g<groups;g+=chunk)consume(buffer+g*plane,g);
        return result.data();
    }
};
}
#ifndef INKLING_TRIAD
int main(int argc,char **argv)try{
    if(argc!=5)return 2;
    std::string mode(argv[1]),kind(argv[2]);
    bool rocket=mode=="rocket",down=kind=="down";
    require((rocket||mode=="cpu") && (down||kind=="gate"),"arguments");
    ggml_cpu_init();
    Reference ref(down,argv[3]);
    Projection p(ref,down,rocket);
    p.pack_cpu();
    std::vector<int32_t> deferred(groups*plane),stream(p.chunk*plane);
    std::cout<<"workspace "<<deferred.size()*4<<" "<<stream.size()*4<<" "<<p.lanes.size()*4<<std::endl;
    // Warm up, then use a balanced four-way order twice. Comparisons are outside timing.
    Vec fused_result;
    for(const char *order:{"GDSF","GDFS","DSGF","SFDG","FGSD","FGSD","SFDG","DSGF","GDFS"}){
        std::cout<<"round "<<order;
        for(auto item=order;*item;++item){
            auto start=Clock::now();
            auto out=*item=='G'?ref.run():p.run(rocket,*item=='S',*item=='S'?stream.data():deferred.data(),*item=='F');
            double dt=ms(start);
            if(memcmp(out,ref.expected.data(),M*H*4)){
                float diff=0;
                for(int i=0;i<M*H;++i)diff=std::max(diff,std::abs(out[i]-ref.expected[i]));
                std::cerr<<*item<<" max "<<diff<<std::endl;
                throw std::runtime_error("projection mismatch");
            }
            if(*item=='F' && fused_result.empty())fused_result.assign(out,out+M*H);
            std::cout<<" "<<dt;
        }
        std::cout<<std::endl;
    }
    uint64_t stats[2]{};
#ifdef INKLING_ROCKET
    g1w8_ledger(stats);
#endif
    require(stats[0]==uint64_t(rocket?18*3*groups:0) && stats[1]==stats[0],"job count");
    std::cout<<"jobs "<<stats[0]<<" "<<stats[1]<<std::endl;
    // Final variant S and fused CPU must agree before graph replay.
    require(fused_result.size()==M*H && !memcmp(fused_result.data(),p.result.data(),M*H*4),
            "fused and streamed results");
    std::ofstream out(argv[4],std::ios::binary);
    out.write(reinterpret_cast<const char*>(p.result.data()),M*H*4);
    out.close();
    require(out.good(),"output");
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
#endif
