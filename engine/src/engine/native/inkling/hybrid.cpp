// SPDX-License-Identifier: AGPL-3.0-only
// Experimental single-session CPU dispatch. GGML codebooks and ARM reduction order: see NOTICE.
#define INKLING_HYBRID
#include "graph.cpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <utility>

namespace {
constexpr int groups = 72, width = 32;
#include "tiles.inc"
// One scratch area for the serial benchmark. No nested OpenMP teams.
struct Gate {
    static constexpr int P=128;
    int M=0, expert=0, rows[P]{}, calls=0, routed=0, threshold=0;
    bool down=false;
    Tiles t{false,P};
    T w{}, scale{};
    std::exception_ptr error;
    struct { float factor; } ref;
    Vec result=Vec(P*H);
    static double ms(Clock::time_point start){
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
#include "fused.inc"
    // Only the repeated backbone can reuse weights within one prompt.
    // Swap buffers between graph nodes, never during the parallel fill.
    struct Slot {
        const void *key=nullptr;
        std::vector<int8_t> bytes;
        Vec factors, scales;
    } slots[12];
    static constexpr size_t payload=H*groups*32+sizeof(float)*H*(groups+9);
    static_assert(12*payload<=72u*1024*1024);
    int layer=0, hits=0, allocated=0;
    Slot *active=nullptr;
    bool reuse=false;
    void exchange(Slot &slot){
        codes.swap(slot.bytes);
        multipliers.swap(slot.factors);
        super.swap(slot.scales);
    }
    void select(){
        if(active)exchange(*active);
        active=nullptr;
        reuse=false;
        if(layer<6 || layer>=18)return;
        auto &slot=slots[layer-6];
        auto key=static_cast<const char*>(w->data)+expert*w->nb[2];
        if(!slot.key){
            slot.bytes.resize(codes.size());
            slot.factors.resize(multipliers.size());
            slot.scales.resize(super.size());
            ++allocated;
        }
        reuse=slot.key==key;
        hits+=reuse;
        slot.key=key;
        exchange(slot);
        active=&slot;
    }
    Gate(){
        codes.resize(H*groups*32);
        multipliers.resize(H*groups);
        super.resize(H*9);
    }
} gate;

// GGML CPU interprets -1 as an empty slot. Keep original IDs for probabilities.
void mask(T dst,const ggml_tensor *ids,const ggml_tensor *x,int ith,int,void*) try {
    if(ith!=0)return;
    auto &g=gate;
    g.M=0;
    auto out=static_cast<int32_t*>(dst->data);
    memcpy(out,ids->data,8*128*4);
    if(g.error)return;
    int count[128]{};
    for(int i=0;i<8*128;++i){
        require(out[i]>=0 && out[i]<128,"expert ID");
        ++count[out[i]];
    }
    g.expert=std::max_element(count,count+128)-count;
    if(count[g.expert]<g.threshold || count[g.expert]>128)return;
    g.select();
    g.ref.factor=g.scale?static_cast<float*>(g.scale->data)[g.expert]:1.f;
    for(int i=0;i<8*128;++i)if(out[i]==g.expert){
        g.t.activation(static_cast<const float*>(x->data)+(i/8)*H,g.M);
        g.rows[g.M++]=i;
    }
    for(int i=0;i<g.M;++i)out[g.rows[i]]=-1;
    ++g.calls;
    g.routed+=g.M;
} catch(...){ gate.M=0;gate.error=std::current_exception(); }

void fill_gate(T dst,const ggml_tensor *,const ggml_tensor *,int ith,int nth,void*){
    auto &g=gate;
    if(!g.M)return;
    int first=4*((H/4)*ith/nth),last=4*((H/4)*(ith+1)/nth);
    if(!g.reuse){
        auto base=static_cast<const char*>(g.w->data)+g.expert*g.w->nb[2];
        for(int j=first;j<last;++j)g.t.weights(base+j*g.w->nb[1],j);
        g.pack_range(first,last);
    }
    g.fused<false>(first,last);
    for(int i=0;i<g.M;++i)
        memcpy(static_cast<float*>(dst->data)+g.rows[i]*H+first,
               &g.result[i*H+first],4*(last-first));
}
T hybrid_gate(Step &s,T w,T x,T ids,T scale){
    if(!gate.threshold)return ggml_mul_mat_id_ext(s.c,w,x,ids,scale,nullptr);
    require(w->ne[0]==H && w->ne[1]==H && w->ne[2]==128 &&
            x->type==GGML_TYPE_F32 && x->ne[0]==H && x->ne[1]==1 &&
            x->ne[2]==128 && ggml_is_contiguous(x) && ids->type==GGML_TYPE_I32 &&
            ids->ne[0]==8 && ids->ne[1]==128,"gate layout");
    require(!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==128 &&
            ggml_is_contiguous(scale)),"gate scale");
    gate.layer=s.layer;
    gate.w=w;
    gate.scale=scale;
    auto cold=ggml_map_custom2(s.c,ggml_cont(s.c,ids),x,mask,1,nullptr);
    auto y=ggml_mul_mat_id_ext(s.c,w,x,cold,scale,nullptr);
    require(ggml_is_contiguous(y),"gate result");
    return ggml_map_custom2_inplace(s.c,y,cold,fill_gate,GGML_N_TASKS_MAX,nullptr);
}
std::string prefix;
void trace(int slot,const float *x,int n) {
    std::ofstream out(prefix+"l_out-"+std::to_string(slot),std::ios::binary);
    out.write(reinterpret_cast<const char*>(x),4*n);
    out.close();
    require(out.good(),"state write");
}
}
int main(int argc,char **argv) try {
    if(argc!=4)return 2;
    gate.threshold=std::stoi(argv[3]);
    require(gate.threshold>=0 && gate.threshold<=128,"threshold");
    int ids[130];
    if(!std::ifstream(argv[2],std::ios::binary).read((char*)ids,sizeof(ids)))return 3;
    unsigned char plan[96];
    for(int i=0;i<48;++i){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    Session s(argv[1],0);
    Vec z(V);
    std::cout<<std::setprecision(10);
    for(int j=0;j<3;++j) {
        prefix="128_"+std::to_string(j)+"_";
        auto start=Clock::now();
        forward(s,ids+(j?127+j:0),j?1:128,plan,z.data(),trace);
        std::cout<<"step "<<j<<" ms "<<Gate::ms(start)<<std::endl;
        if(gate.error)std::rethrow_exception(gate.error);
        if(!std::ofstream(prefix+"logits",std::ios::binary).write((char*)z.data(),V*4))return 4;
    }
    std::cout<<"threshold "<<gate.threshold<<" calls "<<gate.calls<<" rows "<<gate.routed<<" hits "<<gate.hits<<" bytes "<<gate.allocated*Gate::payload<<" moe "<<s.times[2]<<std::endl;
    return gate.threshold && !gate.calls ? 5 : 0;
}
catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
