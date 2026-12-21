// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_ADAPTIVE
#define INKLING_TOKEN
#include <iostream>
#include <fstream>
#include <ctime>
#include "graph.cpp"

namespace {
float states[4*48][H];
int saved;
bool record;
void check_state(int slot,const float *src,int n){
    require(slot>=0 && slot<48 && saved<4*48 && n==H,"state");
    if(record)memcpy(states[saved],src,H*4);
    else require(!memcmp(states[saved],src,H*4),"state mismatch");
    ++saved;
}
}
static int64_t ns(clockid_t id){
    timespec t{};
    require(!clock_gettime(id,&t),"clock");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
int main(int argc,char **argv)try{
    if(argc!=5)return 2;
    Session s(argv[1],4);
    require(ink_token(&s,3)==-1 && !ink_cache(&s,256),"cache");
    auto &a=*s.adaptive;
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    int count=std::stoi(argv[3]);
    require(count>0 && count<=96,"count");
    for(int t=0;t<2;t++){
        std::string order=argv[4];
        if(t)std::rotate(order.begin(),order.begin()+order.size()/2,order.end());
        auto prefix=std::string(argv[2])+(t?"/queue":"/porto");
        int ids[128];
        require(bool(std::ifstream(prefix+".i32",std::ios::binary).read((char*)ids,512)),"ids");
        for(int id:ids)require(unsigned(id)<V,"token");
        Vec z(V);
        std::vector<Vec> ref(count+1,Vec(V));
        std::ifstream f(prefix+".bin",std::ios::binary);
        for(auto &r:ref){
            require(bool(f.read((char*)r.data(),V*4)),"oracle");
            for(float x:r)require(std::isfinite(x),"finite");
        }
        ink_reset(&s);
        s.single_down=s.lean_decode=false;
        require(!ink_token(&s,0),"reset");
        std::cout<<"enter "<<t<<" prefill"<<std::endl;
        forward(s,ids,128,plan,z.data(),nullptr);
        require(!memcmp(z.data(),ref[0].data(),V*4),"prefill");
        std::array<History,48> copy;
        std::copy_n(s.state,48,copy.begin());
        std::string checks="01230";
        for(int r=0;r<int(checks.size()+order.size());r++){
            bool verify=r<int(checks.size());
            int mode=(verify?checks[r]:order[r-checks.size()])-'0';
            require(mode>=0 && mode<=3,"mode");
            s.single_down=s.lean_decode=true;
            require(ink_token(&s,mode)==-1,"active state");
            ink_reset(&s);
            require(!ink_token(&s,mode),"select");
            a.one.visits=a.down.singles=0;
            s.position=128;
            std::copy_n(copy.begin(),48,s.state);
            std::fill_n(s.times,4,0.);
            int next=std::max_element(ref[0].begin(),ref[0].end())-ref[0].begin();
            int n=verify?std::min(count,4):count;
            std::cout<<"enter "<<t<<" "<<r<<" "<<mode<<" "<<n<<std::endl;
            saved=0;record=r==0;
            int64_t wall=0,cpu=0;
            std::vector<int64_t> steps;
            steps.reserve(n);
            for(int i=0;i<n;i++){
                auto c=ns(CLOCK_PROCESS_CPUTIME_ID),w=ns(CLOCK_MONOTONIC);
                forward(s,&next,1,plan,z.data(),verify?check_state:nullptr);
                auto dt=ns(CLOCK_MONOTONIC)-w;
                cpu+=ns(CLOCK_PROCESS_CPUTIME_ID)-c;
                wall+=dt;steps.push_back(dt);
                require(!memcmp(z.data(),ref[i+1].data(),V*4),"logits");
                next=std::max_element(z.begin(),z.end())-z.begin();
            }
            require(!verify || saved==48*n,"visits");
            require(a.one.visits==unsigned((mode&1)?46*n:0) &&
                    a.down.singles==unsigned((mode&2)?44*n:0),"coverage");
            std::cout<<"exact "<<t<<" "<<r<<" "<<mode<<" "<<n<<" "<<wall<<" "<<cpu
                     <<" "<<s.times[2]<<" "<<a.one.visits<<" "<<a.down.singles;
            for(auto x:steps)std::cout<<" "<<x;
            std::cout<<std::endl;
        }
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
