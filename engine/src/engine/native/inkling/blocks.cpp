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
    bool replay = false;
    int calls = 0;
    int expert = -1;
    std::string source;
} mode;

float nvscale(uint8_t v) {
    require(v < 127, "invalid UE4M3");
    int e = v >> 3, m = v & 7;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 11 : -10);
}

struct Tiles {
    bool down;
    int m, k;
    std::vector<int8_t> w, a;
    Vec block, sub, act;
    Tiles(bool d, int count) : down(d), m(count), k(d ? 1152 : H),
        w(groups*H*width), a(groups*m*width), block(H*9), sub(H*groups), act(m*groups) {}

    void weights(const void *src, int r) {
        for (int g = 0; g < groups; ++g) {
            auto out = &w[(g*H+r)*width];
            if (down) {
                const auto &b = static_cast<const block_nvfp4 *>(src)[g/4];
                sub[r*groups+g] = nvscale(b.d[g%4]);
                for (int j=0; j<8; ++j) {
                    int q=b.qs[(g%4)*8+j];
                    out[j]=kvalues_mxfp4[q&15];
                    out[j+8]=kvalues_mxfp4[q>>4];
                }
            } else {
                const auto &b = static_cast<const block_iq3_xxs *>(src)[g/8];
                block[r*9+g/8] = ggml_fp16_to_fp32(b.d);
                uint32_t meta;
                memcpy(&meta,b.qs+64+4*(g%8),4);
                sub[r*groups+g] = 0.5f + float(meta>>28);
                for (int j=0; j<8; ++j) {
                    auto grid = iq3xxs_grid[b.qs[(g%8)*8+j]];
                    auto signs = ksigns_iq2xs[(meta>>(7*(j/2)))&127];
                    for (int l=0;l<4;++l) {
                        int v=(grid>>(8*l))&255;
                        out[4*j+l] = (signs & (1<<((j%2)*4+l))) ? -v : v;
                    }
                }
            }
        }
    }

    void activation(const float *src, int i) {
        auto type = down ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        auto quant = ggml_get_type_traits_cpu(type)->from_float;
        require(quant != nullptr, "activation encoder");
        block_q8_0 q0[36];
        block_q8_K qk[9];
        quant(src,down ? static_cast<void*>(q0) : static_cast<void*>(qk),k);
        for (int g=0;g<groups;++g) {
            auto dst=&a[(g*m+i)*width];
            if (down) {
                memcpy(dst,q0[g/2].qs+16*(g%2),16);
                act[i*groups+g]=ggml_fp16_to_fp32(q0[g/2].d);
            } else {
                memcpy(dst,qk[g/8].qs+32*(g%8),32);
                act[i*groups+g]=qk[g/8].d;
            }
        }
    }
    float reduce(int i,int r,const int32_t *dots) const {
        const auto *sc=&sub[r*groups];
        const auto *dy=&act[i*groups];
        if (down) {
            float32x4_t acc=vdupq_n_f32(0);
            for (int g=0;g<groups;g+=4) {
                auto p=vcvtq_f32_s32(vld1q_s32(dots+g));
                auto d=vmulq_f32(vld1q_f32(sc+g),vld1q_f32(dy+g));
                acc=vfmaq_f32(acc,p,d);
            }
            return vaddvq_f32(acc);
        }
        float sum=0;
        for (int g=0;g<groups;g+=8) {
            float even=0,odd=0;
            for (int j=g;j<g+8;j+=2) {
                even += dots[j]*sc[j];
                odd += dots[j+1]*sc[j+1];
            }
            sum=std::fma(block[r*9+g/8]*dy[g],even+odd,sum);
        }
        return sum*0.5f;
    }
};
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
    std::string name=d?"ffn_down_exps":"ffn_gate_up_exps";
    auto w=s.weight(name);
    auto scale=ggml_get_tensor(s.s.w.tensors.get(),(s.prefix+name+".scale").c_str());
    require(!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==128),"scale");
    float factor=scale ? static_cast<float*>(scale->data)[e] : 1.f;
    Tiles t(d,rows.size());
    require(w->type==(d?GGML_TYPE_NVFP4:GGML_TYPE_IQ3_XXS) && w->ne[0]==t.k &&
            w->ne[1]==H && w->ne[2]==128 && input->type==GGML_TYPE_F32 &&
            input->ne[0]==t.k && input->nb[0]==4 && input->ne[1]==(d?8:128) &&
            input->ne[2]==(d?128:1),"matrix");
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
    if(argc!=3 && argc!=4)return 2;
    if(argc==4){mode.replay=true;mode.source=argv[3];}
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
