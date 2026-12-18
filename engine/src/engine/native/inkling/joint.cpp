// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_ADAPTIVE
#define INKLING_MALI_GATE
#define INKLING_PAIR
#include <sched.h>
#include <cstdint>
extern "C" {
void* g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void*);
void* g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
void g1w8_rocket_i8_weights_free(void*,void*);
int g1w8_planes(void*,const int8_t*,int32_t*,void*);
void g1w8_ledger(uint64_t*);
}
#include <cstdint>
#include "graph.cpp"
#include <fstream>
int main(int argc,char **argv)try{
    if(argc!=6)return 2;
    bool live=std::string(argv[5])=="rocket";
    require(live || std::string(argv[5])=="host","backend");
    affinity();
    Session s(argv[1],4);
    int input[128];
    std::string name=argv[2];
    require(bool(std::ifstream(name+".i32",std::ios::binary).read((char*)input,512)),"input");
    for(int id:input)require(unsigned(id)<V,"token");
    int count=std::stoi(argv[3]);
    require(count>0 && count<=192,"size");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    s.adaptive=std::make_unique<Adaptive>(0);
    Vec z(V);
    std::vector<Vec> truth(count+1,Vec(V));
    std::ifstream in(name+".bin",std::ios::binary);
    for(auto &v:truth)require(bool(in.read((char*)v.data(),V*4)),"logits");
    auto pre=Clock::now();
    forward(s,input,128,plan,z.data(),nullptr);
    require(!memcmp(z.data(),truth[0].data(),V*4),"prefill");
    std::cout<<"prefill "<<std::chrono::duration<double,std::milli>(Clock::now()-pre).count()<<std::endl;
    int first=std::max_element(z.begin(),z.end())-z.begin();
    std::array<History,48> copy;
    std::copy_n(s.state,48,copy.begin());
    auto begin=Clock::now();
    s.gate=std::make_unique<MaliGate>();
    for(int i=0;i<24;i++){
        int l=i;
        auto w=s.w.get("blk."+std::to_string(l)+".attn_gate.weight");
        if(w->type==GGML_TYPE_Q8_0)s.gate->add(w,l);
    }
    std::cout<<"setup "<<ms(begin)<<std::endl;
    auto start=Clock::now();
    s.pair=std::make_unique<PairKV>(live,s.w.get("blk.0.attn_k.weight"),s.w.get("blk.0.attn_v.weight"));
    std::cout<<"KV_setup "<<ms(start)<<std::endl;
    for(char mode:std::string(argv[4])){
        require(mode>='0' && mode<='3',"mode");
        s.lean_decode=true;
        s.single_down=mode!='0';
        s.gpu=mode>='2';
        s.use_pair=mode=='3';
        s.gate->completed=0;
        s.pair->completed=0;
        s.avoided=0;
        s.position=128;
        std::copy_n(copy.begin(),48,s.state);
        std::fill_n(s.times,4,0.);
        double total=0,first96=0;
        int next=first;
        for(int i=0;i<count;i++){
            auto start=Clock::now();
            forward(s,&next,1,plan,z.data(),nullptr);
            total+=std::chrono::duration<double>(Clock::now()-start).count();
            if(i==95)first96=total;
            if(memcmp(z.data(),truth[i+1].data(),V*4)){
                std::cout<<"mismatch "<<mode<<" "<<i<<std::endl;return 3;
            }
            next=std::max_element(z.begin(),z.end())-z.begin();
        }
        uint64_t jobs=0;
        jobs=s.gate->completed;
        std::cout<<"jobs "<<jobs<<std::endl;
        int expected=0;
        for(int i=0;i<48;i++)expected+=s.gate->index[plan[2*i]]!=0;
        require(expected && jobs==(s.gpu?uint64_t(expected)*count:0),"dispatch");
        require(s.pair->completed==(s.use_pair?unsigned(count):0),"KV count");
        std::cout<<mode<<" "<<count/total<<" "<<total*1000/count;
        for(auto sec:s.times)std::cout<<" "<<sec*1000/count;
        std::cout<<" "<<next<<" "<<s.avoided/count<<" "<<first96<<std::endl;
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
