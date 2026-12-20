// SPDX-License-Identifier: AGPL-3.0-only
// Included only in the private A76 repack translation unit.
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

namespace rk_tile {
using Clock=std::chrono::steady_clock;
static long pack_us;
static size_t bytes,packed_count;
static std::set<std::string> seen;
static const char *layout(ggml_type t){
    return t==GGML_TYPE_Q4_K?"K256x4":"K32x4";
}
struct Q4 {
    ggml_half d[4],m[4];
    uint8_t scales[3][16];
    uint8_t qs[32][16];
};
struct Q8 {
    ggml_half d[4];
    int8_t qs[4][32];
};
static_assert(sizeof(Q4)==sizeof(block_q4_K)*4 && sizeof(Q8)==sizeof(block_q8_0)*4);
static int pack(ggml_tensor *t,const void *data,size_t size){
    auto start=Clock::now();
    const int n=t->ne[1];
    if(t->type==GGML_TYPE_Q4_K){
        int blocks=t->ne[0]/256;
        auto w=static_cast<const block_q4_K*>(data);
        #pragma omp parallel for num_threads(4) schedule(static) if(size>=262144)
        for(int i=0;i<n;i+=4)for(int b=0;b<blocks;b++){
            auto dst=static_cast<Q4*>(t->data)+(i/4)*blocks+b;
            for(int j=0;j<4;j++){
                const auto &x=w[(i+j)*blocks+b];
                dst->d[j]=x.data.data.d;
                dst->m[j]=x.data.data.dmin;
                for(int k=0;k<12;k++)dst->scales[k/4][4*(k%4)+j]=x.scales[k];
                for(int k=0;k<32;k++)memcpy(dst->qs[k]+4*j,x.qs+4*k,4);
            }
        }
    }else{
        int blocks=t->ne[0]/32;
        auto w=static_cast<const block_q8_0*>(data);
        #pragma omp parallel for num_threads(4) schedule(static) if(size>=262144)
        for(int i=0;i<n;i+=4)for(int b=0;b<blocks;b++){
            auto dst=static_cast<Q8*>(t->data)+(i/4)*blocks+b;
            for(int j=0;j<4;j++){
                const auto &x=w[(i+j)*blocks+b];
                dst->d[j]=x.d;
                memcpy(dst->qs[j],x.qs,32);
            }
        }
    }
    pack_us+=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    bytes+=size;
    ++packed_count;
    fprintf(stderr,"packed %s %s %zu %ld\n",t->name,layout(t->type),bytes,pack_us);
    return 0;
}
static inline float32x4_t load4(const ggml_half *v){
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v)));
}
static inline int32x4_t widen(uint32_t x){
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(x)))));
}
// Four output columns per vector. The min correction and dot each round
// once per superblock, in the same order as the scalar ARM reduction.
template<int R>
static void q4(const Q4 *w,int nb,const block_q8_K *a,float *out,int ld){
    float32x4_t sum[R]={};
    for(int b=0;b<nb;b++){
        auto &x=w[b];
        auto u=vld1q_u8(x.scales[0]),v=vld1q_u8(x.scales[1]),z=vld1q_u8(x.scales[2]);
        auto low=vdupq_n_u8(15);
        uint32x4_t scales[2]={vreinterpretq_u32_u8(vandq_u8(u,vdupq_n_u8(63))),
            vreinterpretq_u32_u8(vorrq_u8(vandq_u8(z,low),vshlq_n_u8(vshrq_n_u8(u,6),4)))};
        uint32x4_t mins[2]={vreinterpretq_u32_u8(vandq_u8(v,vdupq_n_u8(63))),
            vreinterpretq_u32_u8(vorrq_u8(vshrq_n_u8(z,4),vshlq_n_u8(vshrq_n_u8(v,6),4)))};
        int32x4_t dot[R]={},corr[R]={};
        for(int g=0;g<4;g++){
            int32x4_t lo[R]={},hi[R]={};
            for(int j=0;j<8;j+=4){
                int8x16_t yl[R],yh[R];
                for(int r=0;r<R;r++){
                    auto y=a[r*nb+b].qs+64*g+4*j;
                    yl[r]=vld1q_s8(y);
                    yh[r]=vld1q_s8(y+32);
                }
                auto step=[&](auto index){
                    constexpr int lane=decltype(index)::value;
                    auto q=vld1q_u8(x.qs[8*g+j+lane]);
                    auto l=vreinterpretq_s8_u8(vandq_u8(q,low)),h=vreinterpretq_s8_u8(vshrq_n_u8(q,4));
                    for(int r=0;r<R;r++){
                        lo[r]=vdotq_laneq_s32(lo[r],l,yl[r],lane);
                        hi[r]=vdotq_laneq_s32(hi[r],h,yh[r],lane);
                    }
                };
                step(std::integral_constant<int,0>{});
                step(std::integral_constant<int,1>{});
                step(std::integral_constant<int,2>{});
                step(std::integral_constant<int,3>{});
            }
            int i=g/2,j=g%2*2;
            auto s0=widen(scales[i][j]),s1=widen(scales[i][j+1]);
            auto m0=widen(mins[i][j]),m1=widen(mins[i][j+1]);
            for(int r=0;r<R;r++){
                auto s=a[r*nb+b].bsums+4*g;
                dot[r]=vmlaq_s32(vmlaq_s32(dot[r],lo[r],s0),hi[r],s1);
                corr[r]=vmlaq_n_s32(vmlaq_n_s32(corr[r],m0,s[0]+s[1]),m1,s[2]+s[3]);
            }
        }
        auto d=load4(x.d),m=load4(x.m);
        for(int r=0;r<R;r++){
            float scale=a[r*nb+b].d;
            sum[r]=vfmsq_f32(sum[r],vmulq_n_f32(m,scale),vcvtq_f32_s32(corr[r]));
            sum[r]=vfmaq_f32(sum[r],vmulq_n_f32(d,scale),vcvtq_f32_s32(dot[r]));
        }
    }
    for(int r=0;r<R;r++)vst1q_f32(out+r*ld,sum[r]);
}
// The pinned llamafile path accumulates all blocks in one vector per
// output for a batch. Single-row GGML splits even and odd blocks.
// Keep that distinction on the tail of a multi-row input as well.
template<int R,bool Single,bool Mapped=false,bool Transpose=false>
static void q8(const void *weights,int nb,const block_q8_0 *a,float *out,int ld){
    float32x4_t sum[R][4][Single?2:1]={};
    for(int b=0;b<nb;b++){
        float32x4_t d;
        int8x16_t l[4],h[4];
        if constexpr(Mapped){
            uint16x4_t scales{};
            #pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto &x=static_cast<const block_q8_0*>(weights)[j*nb+b];
                scales[j]=x.d;
                l[j]=vld1q_s8(x.qs);
                h[j]=vld1q_s8(x.qs+16);
            }
            d=vcvt_f32_f16(vreinterpret_f16_u16(scales));
        }else{
            auto &x=static_cast<const Q8*>(weights)[b];
            d=load4(x.d);
            for(int j=0;j<4;j++){
                l[j]=vld1q_s8(x.qs[j]);h[j]=vld1q_s8(x.qs[j]+16);
            }
        }
        int k=Single?(b&1):0;
        #pragma GCC unroll 3
        for(int r=0;r<R;r++){
            auto &y=a[r*nb+b];
            auto v=vld1q_s8(y.qs),u=vld1q_s8(y.qs+16);
            auto scales=vmulq_n_f32(d,GGML_CPU_FP16_TO_FP32(y.d));
            #pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto p=vdotq_s32(vdotq_s32(vdupq_n_s32(0),l[j],v),h[j],u);
                sum[r][j][k]=vaddq_f32(sum[r][j][k],vmulq_n_f32(vcvtq_f32_s32(p),scales[j]));
            }
        }
    }
    for(int r=0;r<R;r++)for(int j=0;j<4;j++){
        float value=vaddvq_f32(sum[r][j][0]);
        if constexpr(Single)value+=vaddvq_f32(sum[r][j][1]);
        if constexpr(Transpose)out[j*ld+r]=value;
        else out[r*ld+j]=value;
    }
}
static void run(ggml_compute_params *params,ggml_tensor *op){
    auto w=op->src[0],x=op->src[1];
    bool four=w->type==GGML_TYPE_Q4_K;
    int k=w->ne[0],n=w->ne[1],rows=x->ne[1],planes=x->ne[2];
    int ith=params->ith,nth=params->nth;
    if(!ith && seen.size()<packed_count && seen.insert(w->name).second)
        fprintf(stderr,"kernel %s %s %s %ld %ld\n",w->name,ggml_backend_buffer_name(w->buffer),
                layout(w->type),long(k),long(n));
    auto type=four?GGML_TYPE_Q8_K:GGML_TYPE_Q8_0;
    auto quant=ggml_get_type_traits_cpu(type)->from_float;
    size_t stride=ggml_row_size(type,k);
    GGML_ASSERT(x->ne[3]==1 && w->ne[2]==1 && x->nb[0]==4 && op->nb[0]==4 &&
                params->wsize>=stride*rows*planes);
    auto a=static_cast<char*>(params->wdata);
    for(int i=ith;i<rows*planes;i+=nth)
        quant((float*)((char*)x->data+i/rows*x->nb[2]+i%rows*x->nb[1]),a+i*stride,k);
    ggml_barrier(params->threadpool);
    constexpr int tile=4;
    int start=(n/tile)*ith/nth,stop=(n/tile)*(ith+1)/nth;
    for(int p=0;p<planes;p++)for(int i=start;i<stop;i++){
        auto dst=(float*)((char*)op->data+p*op->nb[2])+i*tile;
        int ld=op->nb[1]/4;
        int nb=k/(four?256:32);
        for(int r=0;r<rows;){
            auto input=a+(p*rows+r)*stride;
            int batch=four?4:3;
            int count=rows-r>=batch?batch:1;
            if(four){
                auto fn=count==4?q4<4>:q4<1>;
                fn(static_cast<const Q4*>(w->data)+i*nb,nb,(const block_q8_K*)input,dst+r*ld,ld);
            }else{
                auto fn=count==3?q8<3,false>:rows==1?q8<1,true>:q8<1,false>;
                fn(static_cast<const Q8*>(w->data)+i*nb,nb,(const block_q8_0*)input,dst+r*ld,ld);
            }
            r+=count;
        }
    }
}
}

// One serialized graph per private benchmark process. Read original GGUF
// rows and transpose their scales in registers only for prompt batches.
#include <atomic>
namespace rk_tile {
static std::atomic<int> mapped{0};
}
extern "C" void rk_arm_set(int);
extern "C" bool rk_arm_mapped(const ggml_compute_params*,ggml_tensor*);
extern "C" __attribute__((visibility("default"))) void rk_arm_set(int active){
    rk_tile::mapped.store(active);
}
extern "C" bool rk_arm_mapped(const ggml_compute_params *params,ggml_tensor *op){
    using namespace rk_tile;
    int mode=mapped.load();
    if(!mode)return false;
    auto w=op->src[0],x=op->src[1];
    if(w->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 || op->type!=GGML_TYPE_F32 ||
       x->ne[1]<2 || ggml_n_dims(w)!=2 || ggml_n_dims(x)!=2 ||
       !ggml_is_contiguous(w) || !ggml_is_contiguous(op) ||
       w->ne[1]%4 || w->ne[0]%32)return false;
    int rows=x->ne[1],n=w->ne[1],nb=w->ne[0]/32;
    int ith=params->ith,nth=params->nth;
    if(!ith && seen.insert(w->name).second)
        fprintf(stderr,"mapped %s %s %s %ld %ld\n",w->name,ggml_backend_buffer_name(w->buffer),mode==2?"A32x4":"K32x4",
                long(w->ne[0]),long(n));
    auto a=static_cast<const block_q8_0*>(params->wdata);
    GGML_ASSERT(params->wsize>=size_t(nb)*rows*sizeof(*a));
    int start=(n/4)*ith/nth,stop=(n/4)*(ith+1)/nth;
    auto weights=static_cast<const block_q8_0*>(w->data);
    auto dst=static_cast<float*>(op->data);
    int completed=0;
    if(mode==2 && rows>=4){
        // Reorder only activations, four rows per group. Reuse this small
        // buffer on the owning thread, leaving the GGUF mmap untouched.
        static thread_local std::vector<Q8> scratch;
        int groups=rows/4;
        scratch.resize(size_t(groups)*nb);
        for(int g=0;g<groups;g++)for(int b=0;b<nb;b++){
            auto &t=scratch[g*nb+b];
            for(int j=0;j<4;j++){
                auto &v=a[(4*g+j)*nb+b];
                t.d[j]=v.d;
                memcpy(t.qs[j],v.qs,32);
            }
        }
        for(int i=start*4;i<stop*4;){
            int count=stop*4-i>=3?3:1;
            auto fn=count==3?q8<3,false,false,true>:q8<1,false,false,true>;
            for(int g=0;g<groups;g++)
                fn(scratch.data()+g*nb,nb,weights+i*nb,dst+4*g*n+i,n);
            i+=count;
        }
        completed=4*groups;
    }
    for(int i=start;i<stop;i++){
        for(int r=completed;r<rows;){
            int count=rows-r>=3?3:1;
            auto fn=count==3?q8<3,false,true>:q8<1,false,true>;
            fn(weights+4*i*nb,nb,a+r*nb,dst+r*n+4*i,n);
            r+=count;
        }
    }
    return true;
}
