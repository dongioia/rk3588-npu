// SPDX-License-Identifier: AGPL-3.0-only
// Full graph benchmark. One session, one caller, no routing hints from an oracle.
#define INKLING_ADAPTIVE
#define INKLING_GRAPH8
#include "graph.cpp"
#include "graph8.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <ctime>

namespace {
double elapsed8(Clock::time_point t){
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
double cpu8(){
    timespec t{};
    require(!clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t),"process clock");
    return t.tv_sec*1000.+t.tv_nsec*1e-6;
}
struct Resident {
    int layer=-1, ids[4]{};
    std::unique_ptr<Bank8,decltype(&release8)> bank{nullptr,release8};
};
struct Trial {
    Resident cache[3];
    int visits=0,calls=0,rows=0,rejected=0,failed=0;
    bool live=false;
    char mode='A';
    double setup=0,provider=0;
    void reset(char m){
        mode=m;
        visits=calls=rows=rejected=failed=0;
        setup=provider=0;
    }
};
Trial *trial;

void Adaptive::select8(const float *x){
    std::fill_n(routed,E,nullptr);
    auto &t=*trial;
    ++t.visits;
    if(t.mode=='A' || t.failed || rows!=128 || layer<6 || layer>17)return;
    const int limit[]={109,50,48,47};
    Work *choice[4]{};
    Routed8 r[4]{};
    for(int k=0;k<4;k++){
        for(int p=0;p<jobs;p++){
            auto &wq=work[p];
            if(wq.count<(k?32:80) || wq.count>limit[k] ||
               std::find(choice,choice+k,&wq)!=choice+k)continue;
            auto best=choice[k];
            if(!best || wq.count>best->count || (wq.count==best->count && wq.id<best->id))
                choice[k]=&wq;
        }
        if(!choice[k])return;
        auto &q=*choice[k];
        r[k]={static_cast<const char*>(w->data)+w->nb[2]*q.id,q.scale,q.row,q.count,nullptr};
    }
    Resident *slot=nullptr;
    for(auto &s:t.cache){
        if(s.layer==-1 || s.layer==layer){slot=&s;break;}
    }
    if(!slot)return;
    try{
        if(!slot->bank){
            if(t.mode!='V')return;
            auto start=Clock::now();
            slot->bank.reset(prepare8(r,t.live));
            require(bool(slot->bank),"setup");
            slot->layer=layer;
            for(int i=0;i<4;i++)slot->ids[i]=choice[i]->id;
            t.setup+=elapsed8(start);
        }
        for(int i=0;i<4;i++)if(slot->ids[i]!=choice[i]->id)return;
        auto start=Clock::now();
        if(!dispatch8(slot->bank.get(),r,x)){++t.failed;return;}
        t.provider+=elapsed8(start);
        ++t.calls;
        for(auto &q:r)t.rows+=q.count;
        if(t.mode=='V'){
            Vec check(rows*8*H);
            std::cout<<"group "<<layer;
            for(int k=0;k<4;k++){
                std::cout<<" "<<choice[k]->id<<" "<<r[k].count;
                for(int j=0;j<H;j+=4)compute(*choice[k],j,check.data());
                for(int i=0;i<r[k].count;i++)
                    require(!memcmp(check.data()+r[k].rows[i]*H,r[k].result+i*H,H*sizeof(float)),"expert");
            }
            std::cout<<std::endl;
            // Deliberately reject the first verified result. With no pointers
            // published, the normal four-worker graph recomputes all four jobs.
            if(t.calls==1)const_cast<float*>(r[0].result)[0]=NAN;
        }
        for(auto &q:r)if(!std::all_of(q.result,q.result+q.count*H,[](float v){return std::isfinite(v);})){
            ++t.rejected;
            if(t.mode!='V'||t.calls!=1)++t.failed;
            return;
        }
        for(int i=0;i<4;i++)routed[choice[i]->id]=r[i].result;
    }catch(...){++t.failed;} // Never unwind across GGML worker callbacks.
}
void benchmark(Session &s,const std::string &prefix,int text,bool live){
    int ids[128];
    Vec gold(9*V),z(V);
    require(bool(std::ifstream(prefix+".i32",std::ios::binary).read((char*)ids,sizeof ids)),"ids");
    require(bool(std::ifstream(prefix+".bin",std::ios::binary).read((char*)gold.data(),gold.size()*4)),"oracle");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    Trial current;
    trial=&current;current.live=live;
    int hits=0,matched=0;
    for(char m:std::string(live?(text?"VCAAC":"VACCA"):"VC")){
        std::cout<<"enter "<<text<<" "<<m<<std::endl;
        ink_reset(&s);
        current.reset(m);
        int next=0;
        double wall[2]{},cpu[2]{};
        uint64_t before[2]{},after[2]{};
        g1w8_ledger(before);
        for(int i=0;i<=8;i++){
            double times[4];
            double c=cpu8();
            auto start=Clock::now();
            int rc=ink_run(&s,i?&next:ids,i?1:128,plan,z.data(),nullptr,times);
            wall[i!=0]+=elapsed8(start);
            cpu[i!=0]+=cpu8()-c;
            require(!rc && !memcmp(gold.data()+i*V,z.data(),V*4),"graph logits");
            next=std::max_element(z.begin(),z.end())-z.begin();
            if(!i)g1w8_ledger(after);
        }
        uint64_t last[2]{};
        g1w8_ledger(last);
        require(!current.failed && current.rejected==(m=='V') && current.visits>0,"provider");
        if(m=='V'){hits=current.calls;matched=current.rows;require(hits>0,"no route");}
        require(current.calls==(m=='A'?0:hits) && current.rows==(m=='A'?0:matched),"coverage");
        uint64_t n=live?current.calls*9:0;
        require(after[0]-before[0]==n && after[1]-before[1]==6*n &&
                after[0]==last[0] && after[1]==last[1],"ledger");
        std::cout<<"exact "<<text<<" "<<m<<" "<<wall[0]<<" "<<wall[1]<<" "<<cpu[0]<<" "<<cpu[1]
                 <<" "<<current.visits<<" "<<current.calls<<" "<<current.rows<<" "<<current.setup
                 <<" "<<current.provider<<" "<<current.rejected<<" "<<n<<std::endl;
    }
    trial=nullptr;
}
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live || std::string(argv[1])=="host","backend");
    Session s(argv[2],4);
    require(!ink_cache(&s,256),"cache");
    std::cout<<std::setprecision(10);
    benchmark(s,std::string(argv[3])+"/chart",0,live);
    benchmark(s,std::string(argv[3])+"/garden",1,live);
    uint64_t ledger[2]{};
    g1w8_ledger(ledger);
    std::cout<<"ledger "<<ledger[0]<<" "<<ledger[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
