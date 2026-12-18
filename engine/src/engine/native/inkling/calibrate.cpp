// SPDX-License-Identifier: AGPL-3.0-only
// Offline probe only. Capture the actual ggml_mul_mat_id inputs and outputs.
#define INKLING_CALIBRATE
#ifdef INKLING_REPLAY
#include <utility>
#endif
#include "graph.cpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <cstdint>

namespace {
int export_layer=-1;
#ifdef INKLING_REPLAY
// Only the first visit of one physical layer, same input and same routing.
struct Replacement {
    int token, slot;
    Vec values;
};
std::vector<Replacement> replacement;
bool armed=false, applied=false;
void substitute(T dst, const ggml_tensor *, int, int, void *) {
    for (const auto &r : replacement) {
        auto base=static_cast<char*>(dst->data)+r.token*dst->nb[2]+r.slot*dst->nb[1];
        std::memcpy(base,r.values.data(),H*sizeof(float));
    }
}
T replay_gate(ggml_context *c, T x, int layer) {
    if(!armed || layer!=export_layer || replacement.empty() || applied) return x;
    require(x->type==GGML_TYPE_F32 && x->nb[0]==4 && x->ne[0]==H &&
            x->ne[1]==8 && x->ne[2]==128,"replay gate layout");
    applied=true;
    return ggml_map_custom1_inplace(c,x,substitute,1,nullptr);
}
#endif
struct Error {
    double signal=0, noise=0;
    void add(double target, double actual) {
        require(std::isfinite(target) && std::isfinite(actual),"nonfinite projection");
        signal+=target*target;
        noise+=(actual-target)*(actual-target);
    }
    double relative() const { return signal>0 ? std::sqrt(noise/signal) : -1; }
};
struct Sample {
    std::vector<int8_t> codes;
    float scale;
    const float *ref;
    bool validation;
};
float step(const float *x,int k,int limit) {
    float peak=0;
    for(int i=0;i<k;++i) {
        require(std::isfinite(x[i]),"nonfinite vector");
        peak=std::max(peak,std::abs(x[i]));
    }
    return peak==0 ? 1 : peak/limit;
}
int code(float x,float s,int limit) {
    return std::clamp(int(nearbyintf(x/s)),-limit,limit);
}
const float *row(T t,int j,int k) {
    require(t->type==GGML_TYPE_F32 && t->nb[0]==4 && j<t->ne[1] && k<t->ne[2],"activation shape");
    return reinterpret_cast<const float*>(static_cast<const char*>(t->data)+j*t->nb[1]+k*t->nb[2]);
}
struct Packed {
    std::vector<uint8_t> data;
    Vec scales;
    int bits,k;
    Packed(int b,int cols,int rows):data(size_t(cols)*rows*b/8),scales(rows),bits(b),k(cols){}
    void encode(int r,const float *w) {
        int limit=bits==4 ? 7 : 127;
        float s=scales[r]=step(w,k,limit);
        auto dst=data.data()+size_t(r)*k*bits/8;
        if(bits==8) {
            for(int i=0;i<k;i++)dst[i]=uint8_t(code(w[i],s,127));
        } else {
            // Signed even-K in high nibble, before Rocket tile permutation.
            for(int i=0;i<k;i+=2)
                dst[i/2]=((code(w[i],s,7)&15)<<4)|(code(w[i+1],s,7)&15);
        }
    }
    double apply(int r,const Sample &x) const {
        auto src=data.data()+size_t(r)*k*bits/8;
        int32_t sum=0;
        if(bits==8){
            for(int i=0;i<k;++i)sum+=int8_t(src[i])*int(x.codes[i]);
        } else {
            for(int i=0;i<k;i+=2){
                int v=src[i/2];
                sum+=((v>>4)^8)*int(x.codes[i])-8*int(x.codes[i]);
                sum+=(((v&15)^8)-8)*int(x.codes[i+1]);
            }
        }
        return double(sum)*x.scale*scales[r];
    }
};
void probe(Step &s,int expert,const std::vector<int>& slots,bool down) {
    std::string name=down?"ffn_down_exps":"ffn_gate_up_exps";
    auto w=s.weight(name);
    auto scale=ggml_get_tensor(s.s.w.tensors.get(),(s.prefix+name+".scale").c_str());
    require(!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==128),"scale shape");
    float factor=scale?static_cast<float*>(scale->data)[expert]:1.f;
    int k=w->ne[0], rows=w->ne[1];
    require(k==(down?1152:2304) && rows==2304 && w->ne[2]==128 && factor>0,"expert dimensions");
    auto decode=ggml_get_type_traits(w->type)->to_float;
    require(decode!=nullptr,"no decoder");
    std::vector<Sample> samples;
    int valid=0;
    for(int i=0;i<128;++i)if(slots[i]>=0){
        auto x=down ? row(s.activated,slots[i],i) : row(s.normalized,i,0);
        auto y=row(down?s.down:s.gate_up,slots[i],i);
        Sample a{std::vector<int8_t>(k),step(x,k,127),y,i>=64};
        for(int j=0;j<k;j++)a.codes[j]=code(x[j],a.scale,127);
        valid+=a.validation;
        samples.push_back(std::move(a));
    }
    Vec tmp(k);
    auto base=static_cast<const uint8_t*>(w->data)+size_t(expert)*w->nb[2];
    for(int bits:{4,8}) {
        auto start=Clock::now();
        Packed packed(bits,k,rows);
        for(int r=0;r<rows;++r){
            decode(base+r*w->nb[1],tmp.data(),k);
            for(auto &x:tmp)x*=factor;
            packed.encode(r,tmp.data());
        }
        double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        if (s.layer == export_layer && bits == 8) {
            // Private fixture, kept on the test device. No padding in the file.
            std::ofstream out(down?"down.bin":"gate.bin",std::ios::binary);
            int32_t header[]={int32_t(samples.size()), k, rows};
            out.write(reinterpret_cast<char*>(header),sizeof(header));
            out.write(reinterpret_cast<const char*>(packed.data.data()),packed.data.size());
            for(const auto &a:samples)out.write(reinterpret_cast<const char*>(a.codes.data()),k);
            out.close();
            require(out.good(),"fixture write");
        }
#ifdef INKLING_REPLAY
        if(bits==8 && !down && s.layer==export_layer) {
            size_t j=0;
            for(int i=0;i<128;++i)if(slots[i]>=0) {
                Replacement rec{i,slots[i],Vec(rows)};
                for(int r=0;r<rows;++r)rec.values[r]=float(packed.apply(r,samples.at(j)));
                replacement.push_back(std::move(rec));
                ++j;
            }
        }
#endif
        Error error[2];
        for(int r=0;r<rows;++r)for(auto &a:samples)
            error[a.validation].add(a.ref[r],packed.apply(r,a));
        std::cout<<"matrix "<<s.layer<<" "<<name<<" "<<ggml_type_name(w->type)<<" "
                 <<bits<<" "<<samples.size()-valid<<" "<<valid<<" "<<error[0].relative()
                 <<" "<<error[1].relative()<<" "<<elapsed<<" "<<packed.data.size()+rows*4
                 <<" "<<w->nb[2]<<std::endl;
    }
}
void collect(Step &s,int slot){
#ifdef INKLING_REPLAY
    if(applied)return;
#endif
    require(s.n==128 && s.selected->type==GGML_TYPE_I32,"routing");
    int counts[128]{}, first[128]{};
    auto id=[&](int i,int j) {
        auto p=static_cast<const char*>(s.selected->data)+i*s.selected->nb[1]+j*s.selected->nb[0];
        int e=*reinterpret_cast<const int*>(p);
        require(e>=0&&e<128,"expert ID");
        return e;
    };
    for(int i=0;i<128;i++)for(int j=0;j<8;j++){
        int e=id(i,j);
        ++counts[e];if(i<64)++first[e];
    }
    std::cout<<"routes "<<slot;
    for(int count:counts)std::cout<<" "<<count;
    std::cout<<std::endl;
    if(slot>=24 || (export_layer>=0 && slot!=export_layer))return;
    int e=std::max_element(first,first+128)-first;
    std::vector<int> slots(128,-1);
    for(int i=0;i<128;++i)for(int j=0;j<8;++j)if(id(i,j)==e)slots[i]=j;
    probe(s,e,slots,false);
    probe(s,e,slots,true);
}
}
int main(int argc,char **argv){
    if(argc!=3 && argc!=4)return 2;
    if(argc==4) {
        export_layer=std::stoi(argv[3]);
        require(export_layer>=0 && export_layer<24,"fixture layer");
    }
    for (int bits : {4,8}) {
        int limit=bits==4 ? 7 : 127;
        Packed test(bits,4,2);
        float values[]={float(-limit),1.f,-2.f,float(limit)};
        Sample a{{1,-2,3,-4},1.f,nullptr,false};
        test.encode(1,values);
        test.encode(0,values);
        for (int r : {0,1})
            require(test.apply(r,a)==-5*limit-8,"signed packing");
    }
    int ids[128];
    if(!std::ifstream(argv[2],std::ios::binary).read((char*)ids,sizeof(ids)))return 3;
    unsigned char plan[96];
    for(int i=0;i<48;++i){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    std::cout<<std::setprecision(10);
    Session s(argv[1],0);
    Vec z(V);
    forward(s,ids,128,plan,z.data(),nullptr);
    if(!std::ofstream("calibration.f32",std::ios::binary).write((char*)z.data(),V*4))return 4;
#ifdef INKLING_REPLAY
    require(!replacement.empty() && !applied,"missing replacement");
    ink_reset(&s);
    armed=true;
    Vec test(V);
    forward(s,ids,128,plan,test.data(),nullptr);
    require(applied,"replay skipped");
    double delta=0,mae=0;
    for(int i=0;i<V;++i){
        require(std::isfinite(z[i]) && std::isfinite(test[i]),"bad logit");
        double d=std::abs(double(test[i])-z[i]);
        delta=std::max(delta,d);
        mae+=d;
    }
    bool top=std::max_element(z.begin(),z.end())-z.begin()==
             std::max_element(test.begin(),test.end())-test.begin();
    std::cout<<"replay "<<replacement.size()<<" "<<delta<<" "<<mae/V<<" "<<top<<std::endl;
#endif
    return 0;
}
