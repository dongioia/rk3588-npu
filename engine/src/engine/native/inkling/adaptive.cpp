// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_ADAPTIVE
#include "graph.cpp"
#include <fstream>
#include <iostream>
#include <iomanip>
namespace {
std::string prefix;
int checked=0;
void compare(const std::string &name,const float *src,int n){
    Vec expected(n);
    std::ifstream in(prefix+name,std::ios::binary);
    in.read((char*)expected.data(),4*n);
    require(in && in.peek()==EOF && !memcmp(src,expected.data(),4*n),"reference mismatch");
    ++checked;
}
void trace(int slot,const float *src,int n){
    compare("l_out-"+std::to_string(slot),src,n);
}
}
int main(int argc,char **argv)try{
    if(argc!=8)return 2;
    Session s(argv[1],0);
    int input[2][130];
    for(int i=0;i<2;i++)
        require(bool(std::ifstream(argv[2+i],std::ios::binary).read((char*)input[i],520)),"input");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    int mib=std::stoi(argv[6]);
    require(mib>=0 && mib<=512,"MiB");
    auto cache=std::make_unique<Adaptive>(size_t(mib)<<20);
    std::vector<Vec> truth[2];
    Vec z(V);
    std::cout<<std::setprecision(9);
    for(char mode:std::string(argv[7])){
        bool check=mode=='x'||mode=='y';
        bool control=mode=='p'||mode=='q';
        bool transient=control||mode=='u'||mode=='v';
        bool enabled=check||transient||mode=='A'||mode=='B';
        require(enabled||mode=='a'||mode=='b',"mode");
        int q=mode=='q'||mode=='v'||mode=='y'||mode=='B'||mode=='b';
        if(transient)s.adaptive=std::make_unique<Adaptive>(0);
        else if(enabled)s.adaptive=std::move(cache);
        if(control){
            s.adaptive->threshold=12;
            s.adaptive->use_down=false;
        }
        ink_reset(&s);
        if(enabled){s.adaptive->stats={};s.adaptive->down.visits=0;}
        std::fill_n(s.times,4,0.);
        checked=0;
        double pre=0,decode=0;
        bool first=truth[q].empty();
        int next=0;
        for(int j=0;j<(check?3:17);j++){
            prefix=std::string(argv[4+q])+"/128_"+std::to_string(j)+"_";
            auto start=Clock::now();
            forward(s,j?(check?input[q]+127+j:&next):input[q],j?1:128,plan,z.data(),check?trace:nullptr);
            double sec=std::chrono::duration<double>(Clock::now()-start).count();
            if(j)decode+=sec;else pre=sec;
            if(check)compare("logits",z.data(),V);
            else{
                if(first){require(!enabled,"baseline first");truth[q].push_back(z);}
                else require(!memcmp(z.data(),truth[q][j].data(),V*4),"greedy logit mismatch");
                next=std::max_element(z.begin(),z.end())-z.begin();
            }
        }
        if(check)require(checked==147,"missing trace");
        std::cout<<mode<<" "<<pre<<" "<<decode<<" "<<s.times[2]<<" "<<checked;
        if(enabled){
            auto &a=*s.adaptive;
            require(control ? !a.down.visits : a.down.visits>0,"NVFP4 coverage");
            auto v=a.stats;
            size_t bytes=0;
            for(auto &slot:a.slots)if(slot.data)bytes+=Adaptive::bytes;
            require(bytes<=(size_t(mib)<<20) && v.visits && v.arm_rows,"coverage");
            std::cout<<" "<<v.visits<<" "<<v.arm_rows<<" "<<v.ggml_rows<<" "<<v.hits<<" "<<v.loads
                     <<" "<<v.evictions<<" "<<v.transient<<" "<<bytes;
            if(transient || check)s.adaptive.reset();
            else cache=std::move(s.adaptive);
            if(check)cache=std::make_unique<Adaptive>(size_t(mib)<<20);
        }
        std::cout<<std::endl;
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
