// SPDX-License-Identifier: AGPL-3.0-only
// Experimental CPU and Rocket replay. GGML codebooks and ARM reduction order: see NOTICE.
#define INKLING_BLOCK_TEST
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
struct Mode {
    std::exception_ptr error;
    bool replay = false, compact = false, direct = false;
    int calls = 0;
    int expert = -1;
    std::string source;
} mode;

#include "tiles.inc"
// Single-thread callback inside the active GGML team. Never enable nested
// teams here. The standalone benchmark uses all four workers.
struct LiveFused {
    static constexpr int M=109, P=112;
    bool down;
    Tiles t;
    struct { float factor; } ref;
    Vec result=Vec(M*H);
    LiveFused(bool d,float f):down(d),t(d,P),ref{f}{}
    static double ms(Clock::time_point start){
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
#include "fused.inc"
};
#ifdef INKLING_TRIAD_TRACE
#include "triad_trace.inc"
#endif
struct Op { Step *step; bool down; } ops[2];
void replace(T dst, const ggml_tensor *, const ggml_tensor *ids,
             const ggml_tensor *input, int ith, int, void *ctx) try {
    if (ith != 0 || mode.error) return;
    auto op=*static_cast<Op*>(ctx);
    auto &s=*op.step;
    bool d=op.down;
    const std::string label=d?"down":"gate";
    require(mode.calls++==int(d) && ids->type==GGML_TYPE_I32 && ids->ne[0]==8 &&
            ids->ne[1]==128 && dst->type==GGML_TYPE_F32 && dst->nb[0]==4 &&
            dst->ne[0]==H && dst->ne[1]==8 && dst->ne[2]==128, "layout");
    auto id=[&](int i,int j) {
        int32_t e;
        memcpy(&e,static_cast<const char*>(ids->data)+ids->nb[1]*i+ids->nb[0]*j,4);
        require(e>=0 && e<128,"expert");
        return e;
    };
    int freq[128]{};
    for(int i=0;i<64;++i)for(int j=0;j<8;++j)++freq[id(i,j)];
    int e=std::max_element(freq,freq+128)-freq;
    if(!d)mode.expert=e;
    require(e==mode.expert,"routing drift");
    std::vector<std::pair<int,int>> rows;
    for(int i=0;i<128;++i)for(int j=0;j<8;++j)if(id(i,j)==e)rows.emplace_back(i,j);
    require(rows.size()==109 && freq[e]==53,"fixture routing");
#ifdef INKLING_TRIAD_TRACE
    if(!d){triad_trace(s,dst,ids,input,mode.source,mode.compact);return;}
    return;
#endif
    std::string name=d?"ffn_down_exps":"ffn_gate_up_exps";
    auto w=s.weight(name);
    auto scale=ggml_get_tensor(s.s.w.tensors.get(),(s.prefix+name+".scale").c_str());
    require(!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==128),"scale");
    float factor=scale ? static_cast<float*>(scale->data)[e] : 1.f;
    const int k=d ? 1152 : H;
    require(w->type==(d?GGML_TYPE_NVFP4:GGML_TYPE_IQ3_XXS) && w->ne[0]==k &&
            w->ne[1]==H && w->ne[2]==128 && input->type==GGML_TYPE_F32 &&
            input->ne[0]==k && input->nb[0]==4 && input->ne[1]==(d?8:128) &&
            input->ne[2]==(d?128:1),"matrix");
    if (mode.compact) {
        std::ifstream in(mode.source+"/"+label+".f32",std::ios::binary);
        Vec result(H);
        for(auto [token,slot] : rows) {
            auto ptr=static_cast<char*>(dst->data)+token*dst->nb[2]+slot*dst->nb[1];
            in.read(reinterpret_cast<char*>(result.data()),H*4);
            require(in && memcmp(ptr,result.data(),H*4)==0,"reduced projection mismatch");
            memcpy(ptr,result.data(),H*4);
        }
        require(in.peek()==EOF,"trailing data");
        std::cout<<label<<" exact FP32 "<<rows.size()*H<<std::endl;
        return;
    }
    if (mode.direct) {
        LiveFused live(d,factor);
        for(int r=0;r<H;++r)
            live.t.weights(static_cast<const char*>(w->data)+w->nb[2]*e+w->nb[1]*r,r);
        live.pack_cpu();
        for(int i=0;i<live.M;++i){
            auto [token,slot]=rows[i];
            auto off=d ? slot*input->nb[1]+token*input->nb[2] : token*input->nb[1];
            live.t.activation(reinterpret_cast<const float*>(
                static_cast<const char*>(input->data)+off),i);
        }
        if(d)live.fused<true>(); else live.fused<false>();
        for(int i=0;i<live.M;++i){
            auto [token,slot]=rows[i];
            auto ptr=static_cast<char*>(dst->data)+token*dst->nb[2]+slot*dst->nb[1];
            require(!memcmp(ptr,&live.result[i*H],H*4),"live fused mismatch");
            memcpy(ptr,&live.result[i*H],H*4);
        }
        std::cout<<label<<" live FP32 "<<live.result.size()<<std::endl;
        return;
    }
    Tiles t(d,rows.size());
    if (!mode.replay) {
        // Private routed fixture, consumed only by stream.cpp.
        std::ofstream out(label+".routed",std::ios::binary);
        out.write(reinterpret_cast<const char*>(&factor),sizeof(factor));
        require(w->nb[1]==ggml_row_size(w->type,t.k),"weight stride");
        out.write(static_cast<const char*>(w->data)+w->nb[2]*e,H*w->nb[1]);
        for(auto [token,slot] : rows) {
            auto off=d ? slot*input->nb[1]+token*input->nb[2] : token*input->nb[1];
            out.write(static_cast<const char*>(input->data)+off,t.k*4);
        }
        for(auto [token,slot] : rows)
            out.write(static_cast<const char*>(dst->data)+token*dst->nb[2]+slot*dst->nb[1],H*4);
        out.close();
        require(out.good(),"routed fixture");
    }
    auto start=Clock::now();
    for(int r=0;r<H;++r)t.weights(static_cast<const char*>(w->data)+w->nb[2]*e+w->nb[1]*r,r);
    for(int i=0;i<t.m;++i) {
        auto [token,slot]=rows[i];
        auto off=d ? slot*input->nb[1]+token*input->nb[2] : token*input->nb[1];
        t.activation(reinterpret_cast<const float*>(static_cast<const char*>(input->data)+off),i);
    }
    auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    std::vector<int32_t> raw(groups*t.m*H);
    if(mode.replay) {
        std::ifstream in(mode.source+"/"+label+".i32",std::ios::binary);
        in.read(reinterpret_cast<char*>(raw.data()),raw.size()*4);
        require(in && in.peek()==EOF,"device result size");
    } else {
        std::ofstream out(label+".bin",std::ios::binary);
        out.write(reinterpret_cast<const char*>(t.w.data()),t.w.size());
        out.write(reinterpret_cast<const char*>(t.a.data()),t.a.size());
        out.close();
        require(out.good(),"fixture output");
    }
    double noise=0,signal=0;
    float peak=0,perturb=0;
    for(int i=0;i<t.m;++i) {
        auto [token,slot]=rows[i];
        auto output=reinterpret_cast<float*>(static_cast<char*>(dst->data)+
                                            token*dst->nb[2]+slot*dst->nb[1]);
        for(int r=0;r<H;++r) {
            int32_t dots[groups];
            for(int g=0;g<groups;++g) {
                auto x=&t.a[(g*t.m+i)*width], y=&t.w[(g*H+r)*width];
                int32_t sum=0;
                for(int l=0;l<width;++l) sum+=int(x[l])*int(y[l]);
                auto index=(g*t.m+i)*H+r;
                if(mode.replay)require(raw[index]==sum,"device accumulator");
                dots[g]=mode.replay?raw[index]:sum;
            }
            float v=t.reduce(i,r,dots)*factor;
            require(std::isfinite(v) && std::isfinite(output[r]),"nonfinite output");
            float diff=std::abs(v-output[r]);
            peak=std::max(peak,diff);
            noise+=double(diff)*diff;
            signal+=double(output[r])*output[r];
            if(i==0) {
                auto &sc=t.sub[r*groups];
                float saved=sc;
                sc=0;
                perturb=std::max(perturb,std::abs(v-t.reduce(i,r,dots)*factor));
                sc=saved;
            }
            output[r]=v;
        }
    }
    require(signal>0 && perturb>0,"scale control");
    std::cout<<label<<" rows "<<t.m<<" max "<<peak<<" rel "<<sqrt(noise/signal)
             <<" control "<<perturb<<" prepare_ms "<<elapsed<<std::endl;
} catch (...) { mode.error=std::current_exception(); }
T block_probe(Step &s,T x,T ids,T input,bool down) {
    ops[down]={&s,down};
    return ggml_map_custom3_inplace(s.c,x,ids,input,replace,1,&ops[down]);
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
    if(argc==5 && std::string(argv[3])=="--reduced") {
        mode.compact=true;
        mode.source=argv[4];
    } else if(argc!=3 && argc!=4)return 2;
    if(argc==4 && std::string(argv[3])=="--fused")mode.direct=true;
    else if(argc==4){mode.replay=true;mode.source=argv[3];}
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
        forward(s,ids+(j?127+j:0),j?1:128,plan,z.data(),trace);
        if(mode.error)std::rethrow_exception(mode.error);
        if(!std::ofstream(prefix+"logits",std::ios::binary).write((char*)z.data(),V*4))return 4;
    }
    return mode.calls==2 ? 0 : 5;
}
catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
