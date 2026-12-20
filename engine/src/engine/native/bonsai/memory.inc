// SPDX-License-Identifier: AGPL-3.0-only
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace {
constexpr int words=8*768*M;
alignas(128) static int32_t ram[3][words];
alignas(128) static uint8_t sweep[3][8<<20];
std::vector<float32x4_t> other(M*N);
std::vector<float> second(M*N);
char mode;
bool reverse_order;

using Number=long long;
struct Sample {
    Number v[5]{};
    void add(const Sample &x,int sign=1){
        for(int i=0;i<5;i++)v[i]+=sign*x.v[i];
    }
};
struct alignas(128) Stats { Sample direct,copy,replay; };
Stats stats[3];
struct Events {
    int fd[3];
    Events(){
        perf_event_attr a{};
        a.size=sizeof(a);
        a.type=PERF_TYPE_HARDWARE;
        a.exclude_kernel=a.exclude_hv=1;
        a.read_format=PERF_FORMAT_GROUP;
        int configs[]={PERF_COUNT_HW_CPU_CYCLES,PERF_COUNT_HW_INSTRUCTIONS,PERF_COUNT_HW_CACHE_MISSES};
        for(int i=0;i<3;i++){
            a.config=configs[i];
            fd[i]=syscall(SYS_perf_event_open,&a,0,-1,i?fd[0]:-1,0);
            if(fd[i]<0)std::abort();
        }
    }
    ~Events(){for(int f:fd)close(f);}
    Sample now(){
        Number data[4];
        if(read(fd[0],data,sizeof(data))!=sizeof(data)||data[0]!=3)std::abort();
        timespec w,c;
        if(clock_gettime(CLOCK_MONOTONIC,&w)||clock_gettime(CLOCK_THREAD_CPUTIME_ID,&c))std::abort();
        return {{w.tv_sec*1000000000LL+w.tv_nsec,c.tv_sec*1000000000LL+c.tv_nsec,data[1],data[2],data[3]}};
    }
};
void report(int t,int r){
    for(auto &s:stats){
        std::cout<<"memory "<<t<<" "<<r<<" "<<mode<<" "<<(&s-stats);
        for(auto a:{s.direct,s.copy,s.replay})for(auto n:a.v)std::cout<<" "<<n;
        std::cout<<std::endl;
        s={};
    }
}
}
extern "C" void ink_reduce(int,int first,int count,const int32_t *p){
    if(first<0||first>=N||first%768||count!=8)std::abort();
    int id=first/768;
    auto q=ram[id];
    auto &s=stats[id];
    if(mode=='R'||mode=='C'){
        if(mode=='C')memcpy(q,p,sizeof(ram[id]));
        reduce_gate(first,count,mode=='R'?p:q,carry.data(),out.data());
        return;
    }
    thread_local Events events;
    auto timed=[&](Sample &total,auto fn){
        auto a=events.now();
        fn();
        total.add(events.now());
        total.add(a,-1);
    };
    auto disturb=[&]{
        if(mode=='E'){
            volatile uint8_t *v=sweep[id];
            for(size_t i=0;i<sizeof(sweep[id]);i+=64)v[i]=v[i]+1;
        }
    };
    auto direct=[&]{
        disturb();
        timed(s.direct,[&]{reduce_gate(first,count,p,carry.data(),out.data());});
    };
    auto replay=[&]{
        timed(s.copy,[&]{memcpy(q,p,sizeof(ram[id]));});
        disturb();
        timed(s.replay,[&]{reduce_gate(first,count,q,other.data(),second.data());});
    };
    if(reverse_order){replay();direct();}
    else {direct();replay();}
    if(memcmp(q,p,sizeof(ram[id])))std::abort();
}
