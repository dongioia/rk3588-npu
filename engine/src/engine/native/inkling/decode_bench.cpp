// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_ADAPTIVE
#include "graph.cpp"
#include <iostream>
#include <fstream>

int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    Session s(argv[1],0);
    int input[128];
    require(bool(std::ifstream(argv[2],std::ios::binary).read((char*)input,512)),"input");
    constexpr int n=128,count=16;
    require(n>0&&n<=128&&count>0&&count<=64,"size");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    s.adaptive=std::make_unique<Adaptive>(0);
    Vec z(V);
    for(int id:input)require(unsigned(id)<V,"token");
    forward(s,input,n,plan,z.data(),nullptr);
    int first=std::max_element(z.begin(),z.end())-z.begin();
    std::array<History,48> copy;
    std::copy_n(s.state,48,copy.begin());
    std::vector<Vec> ref;
    for(int mode:{4,8,8,4,4,8,8,4}){
        s.adaptive->wide_decode=mode==8;
        s.position=n;
        std::copy_n(copy.begin(),48,s.state);
        std::fill_n(s.times,4,0.);
        double total=0;
        int next=first;
        for(int i=0;i<count;i++){
            auto start=Clock::now();
            forward(s,&next,1,plan,z.data(),nullptr);
            total+=std::chrono::duration<double>(Clock::now()-start).count();
            if(ref.size()==size_t(i))ref.push_back(z);
            else if(memcmp(z.data(),ref[i].data(),V*4)){
                std::cout<<"mismatch "<<mode<<" "<<i<<std::endl;return 3;
            }
            next=std::max_element(z.begin(),z.end())-z.begin();
        }
        std::cout<<mode<<" "<<count/total<<" "<<total*1000/count;
        for(auto sec:s.times)std::cout<<" "<<sec*1000/count;
        std::cout<<" "<<next<<std::endl;
    }
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
