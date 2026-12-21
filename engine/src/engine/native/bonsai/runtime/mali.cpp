// SPDX-License-Identifier: AGPL-3.0-only
#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>
#include "pair.h"
#include "single64.h"
#include "single192.h"
#include "four_spv.h"
#include "down_spv.h"

#define INKLING_PLACE
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static void require(bool ok,const char *msg) { if (!ok) throw std::runtime_error(msg); }
namespace ff {
#include "four_queue.inc"
}
namespace down {
#include "down_queue.inc"
}
namespace qkv {
#include "qkv_queue.inc"
}
namespace square {
#include "square_queue.inc"
}

struct W { __fp16 scale; unsigned char codes[16]; };
struct X { __fp16 scale; signed char codes[32]; };
static_assert(sizeof(W)==18 && sizeof(X)==34);

static void store_word(void *dst,const unsigned char *src){
    uint32_t v;
    memcpy(&v,src,4);
#ifdef TB_INTERLEAVE
    // Transpose the 4 x 4 matrix of two-bit codes without changing its size.
    uint32_t r=(v^(v>>6))&0x00cc00ccu;
    v^=r^(r<<6);
    r=(v^(v>>12))&0x0000f0f0u;
    v^=r^(r<<12);
#endif
    memcpy(dst,&v,4);
}

// The graph serializes projections. Different groups never alias weight slots.
template<class Queue,int N,int Blocks,int Group>
static void project(int rows,const void *weights,const void *input,float *out) {
    const bool paired=rows<0;
    auto pair=paired?static_cast<const tb_pair*>(weights):nullptr;
    if (paired) rows=1;
    static Queue queue(128,N,2*Blocks,1);
    static std::map<const void*,unsigned> slots;
    static_assert(Queue::prefix==(Group==2?6144:N)*Blocks*20);
    require(rows!=1 || queue.single,"integer dot unavailable");
    if (out) {
        queue.finish_work();
        if (paired) {
            for (int i=0;i<2;i++) memcpy(pair->output[i],(float*)queue.ptr[2]+N*i,(i && Group==2?2048:N)*sizeof(float));
            return;
        }
        for (int i=0;i<rows;i++)
            memcpy(out+2*N*i,(float*)queue.ptr[2]+N*i,N*sizeof(float));
        return;
    }
    auto pack=[&](const void *weights) {
        auto [it,fresh]=slots.emplace(weights,unsigned(slots.size()+1));
        unsigned slot=it->second;
        if (fresh) {
            auto dst=queue.weight(slot);
            auto w=static_cast<const W*>(weights);
            for (int j=0;j<N;j++) for (int b=0;b<Blocks;b++) {
                const auto &v=w[j*Blocks+b];
                for (int t=0;t<4;t++) store_word(dst+(5*b+t)*N+j,v.codes+4*t);
                float scale=v.scale;
                memcpy(dst+(5*b+4)*N+j,&scale,4);
            }
        }
        return slot;
    };
    unsigned slot=pack(paired?pair->weight[0]:weights);
    if constexpr (Group==2) {
        static std::map<unsigned,const void*> gates;
        if (paired) {
            auto [it,fresh]=gates.emplace(slot,pair->weight[1]);
            require(it->second==pair->weight[1],"gate mismatch");
            if (fresh) {
                auto dst=queue.weight(slot)+5*N*Blocks;
                auto w=static_cast<const W*>(pair->weight[1]);
                for (int j=0;j<2048;j++) for (int b=0;b<Blocks;b++) {
                    auto &v=w[j*Blocks+b];
                    for (int t=0;t<4;t++) store_word(dst+(5*b+t)*2048+j,v.codes+4*t);
                    float scale=v.scale;
                    memcpy(dst+(5*b+4)*2048+j,&scale,4);
                }
            }
        }
    } else if (paired) require(pack(pair->weight[1])==slot+1,"nonadjacent FFN weights");
    auto x=static_cast<const X*>(input);
    auto dst=static_cast<int32_t*>(queue.ptr[0]);
    for (int u=0;u<rows*2*Blocks;u++) {
        memcpy(dst+9*u,x[u].codes,32);
        float scale=x[u].scale;
        memcpy(dst+9*u+8,&scale,4);
    }
    queue.cmd=queue.recorded[paired?4:rows==1?3:rows==32?0:rows==64?1:2][slot];
    queue.submit_work();
}

extern "C" int bonsai_submit(int group,int rows,const void *w,const void *x,float *out) noexcept {
    try {
        if (group==5 && rows==1) {
            project<ff::IntegerQueue,6144,64,0>(-1,w,x,out);
            return 1;
        }
        if (group==6 && rows==1) {
            project<qkv::IntegerQueue,4096,64,2>(-1,w,x,out);
            return 1;
        }
        using Job=void(*)(int,const void*,const void*,float*);
        static const Job jobs[]={
            project<ff::IntegerQueue,6144,64,0>, project<down::IntegerQueue,2048,192,1>,
            project<qkv::IntegerQueue,4096,64,2>, project<square::IntegerQueue,2048,64,3>,
            project<square::IntegerQueue,2048,64,4>};
        require(group>=0 && group<5 && (rows==1 || rows==64 || (!group && (rows==32 || rows==128))),"shape");
        jobs[group](rows,w,x,out);
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"Mali disabled (%s)\n",e.what());
        return 0;
    }
}
