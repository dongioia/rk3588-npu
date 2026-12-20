// SPDX-License-Identifier: AGPL-3.0-only
#include <sstream>
extern "C" {
int chain_enabled=0;
int chain_profile=0;
}
namespace {
struct alignas(128) Phase {
    long long submit, wait, last;
    int samples, stage;
};
Phase phases[3];

using Irqs=std::array<long long,3>;
Irqs read_irqs(){
    std::ifstream log("/proc/interrupts");
    Irqs values{-1,-1,-1};
    std::string line;
    while(std::getline(log,line)){
        auto end=line.find_last_not_of(" \t");
        if(end==std::string::npos)continue;
        line.resize(end+1);
        auto name=line.substr(line.find_last_of(" \t")+1);
        int i=name=="fdab0000.npu"?0:name=="fdac0000.npu"?1:name=="fdad0000.npu"?2:-1;
        if(i<0)continue;
        std::istringstream row(line);
        std::string irq;
        row>>irq;
        require(values[i]<0,"duplicate IRQ");
        values[i]=0;
        for(int cpu=0;cpu<8;cpu++){
            long long n;
            require(bool(row>>n)&&n>=0,"IRQ columns");
            values[i]+=n;
        }
    }
    for(auto n:values)require(n>=0,"missing IRQ");
    return values;
}
void chain_report(int text,int r,char m,const Irqs &before,const uint64_t *base){
    uint64_t counts[2];
    g1w8_ledger(counts);
    require(counts[0]-base[0]==192 && counts[1]-base[1]==1536,"per-gate ledger");
    auto after=read_irqs();
    long long total=0;
    for(int i=0;i<3;i++){
        after[i]-=before[i];
        require(after[i]>=0,"IRQ regression");
        total+=after[i];
    }
    require(total==(chain_enabled?192:1536),"completion count");
    std::cout<<"chain "<<text<<" "<<r<<" "<<m<<" "<<counts[0]-base[0]<<" "<<counts[1]-base[1];
    for(auto n:after)std::cout<<" "<<n;
    for(auto &p:phases){
        require(p.samples==(chain_profile?64:0)&&p.stage==0,"phase count");
        std::cout<<" "<<p.submit<<" "<<p.wait;
        p={};
    }
    std::cout<<std::endl;
}
}
extern "C" void chain_stamp(int id,int point){
    if(id<0||id>=3)std::abort();
    auto &p=phases[id];
    if(point!=p.stage)std::abort();
    auto now=ticks(CLOCK_MONOTONIC);
    if(point==1)p.submit+=now-p.last;
    if(point==2){p.wait+=now-p.last;p.samples++;}
    p.last=now;
    p.stage=(point+1)%3;
}
