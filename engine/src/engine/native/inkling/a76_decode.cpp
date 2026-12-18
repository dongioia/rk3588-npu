// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_ADAPTIVE
#include "graph.cpp"
#include <iostream>
#include <fstream>
int main(int argc,char **argv)try{
#ifdef INKLING_LANE_REPLAY
    if(argc!=6)return 2;
#else
    if(argc!=5)return 2;
#endif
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
#ifdef INKLING_MALI_GATE
    auto begin=Clock::now();
    s.gate=std::make_unique<MaliGate>();
    for(int i=0;i<24;i++){
        int l=(i+6)%24;
        auto w=s.w.get("blk."+std::to_string(l)+".attn_gate.weight");
        if(w->type==GGML_TYPE_Q8_0)s.gate->add(w,l);
    }
    std::cout<<"setup "<<ms(begin)<<std::endl;
#endif
#ifdef INKLING_LANE_REPLAY
    std::ifstream replay(argv[5],std::ios::binary);
    s.projection_rows.resize(96*5120);
    require(count==96 && bool(replay.read((char*)s.projection_rows.data(),96*5120*4)) &&
            replay.peek()==EOF,"replay input");
#endif
    for(char mode:std::string(argv[4])){
        require(mode=='0'||mode=='1'||mode=='2',"mode");
        s.lean_decode=mode!='0';
#ifdef INKLING_MALI_GATE
        s.gpu=mode=='2';
        s.gate->completed=0;
#endif
#ifdef INKLING_LANE_REPLAY
        s.substituted=0;
#endif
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
#ifdef INKLING_MALI_GATE
        uint64_t jobs=0;
        jobs=s.gate->completed;
        std::cout<<"jobs "<<jobs<<std::endl;
        int expected=0;
        for(int i=0;i<48;i++)expected+=s.gate->index[plan[2*i]]!=0;
        require(expected && jobs==(s.gpu?uint64_t(expected)*count:0),"dispatch");
#endif
#ifdef INKLING_LANE_REPLAY
        require(s.substituted==3*count,"replay coverage");
        std::cout<<"replay exact "<<s.substituted<<std::endl;
#else
        std::cout<<mode<<" "<<count/total<<" "<<total*1000/count;
        for(auto sec:s.times)std::cout<<" "<<sec*1000/count;
        std::cout<<" "<<next<<" "<<s.avoided/count<<" "<<first96<<std::endl;
#endif
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
