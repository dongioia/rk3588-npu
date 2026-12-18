// SPDX-License-Identifier: AGPL-3.0-only
// Interleaved retention control, one continuous KV history, independent oracle.
#define INKLING_ADAPTIVE
#include "graph.cpp"
#include <fstream>
#include <iostream>
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    Session s(argv[1],0);
    std::string dir=argv[2];
    int ids[LIMIT];
    require(bool(std::ifstream(dir+"/long.i32",std::ios::binary).read((char*)ids,sizeof(ids))),"tokens");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    auto cache=std::make_unique<Adaptive>(256u<<20);
    auto transient=std::make_unique<Adaptive>(0);
    Vec z(V),ref(V);
    for(int step=0;s.position<LIMIT;step++){
        int pos=s.position,n=pos==1024?1:128-pos%128;
        bool retain=step%4==0||step%4==3;
        auto &slot=retain?cache:transient;
        s.adaptive=std::move(slot);
        s.adaptive->stats={};
        auto start=Clock::now();
        forward(s,ids+pos,n,plan,z.data(),nullptr);
        double dt=std::chrono::duration<double>(Clock::now()-start).count();
        std::ifstream in(dir+"/"+std::to_string(s.position)+".f32",std::ios::binary);
        in.read((char*)ref.data(),V*4);
        require(in && in.peek()==EOF && !memcmp(ref.data(),z.data(),V*4),"long-context logits");
        auto a=s.adaptive->stats;
        require((n>=127)==bool(a.visits) && a.arm_rows+a.ggml_rows==8*n*a.visits,"coverage");
        std::cout<<s.position<<" "<<n<<" "<<retain<<" "<<dt<<" "<<a.arm_rows<<" "<<a.hits<<" "<<a.loads<<" "<<a.evictions<<std::endl;
        slot=std::move(s.adaptive);
    }
    std::cout<<"exact"<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
