// SPDX-License-Identifier: AGPL-3.0-only
#define INK_CONCURRENT
#include "bundled.cpp"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <iomanip>
#include <sched.h>

#ifdef INK_TAIL8
namespace {
constexpr int EXTRA=47;
struct alignas(64) Marks { Clock::time_point t[6]; };
Marks timeline[3][4];
#ifdef INK_COLUMNS8
#include "columns8.inc"
#endif
}
extern "C" void tail_mark(int worker,int event){
    if(unsigned(worker)>3 || unsigned(event)>=6 || start_group%24 || unsigned(start_group)>=72)
        std::abort();
    timeline[start_group/24][worker].t[event]=Clock::now();
#ifdef INK_COLUMNS8
    if(event==1)windows.mark(start_group/24,worker);
#endif
}
#endif
namespace {
// The caller owns Rocket. The same four workers prepare every group.
struct Team {
    Projection &a;
    Batch<50> &b;
    Batch<48> &c;
    std::mutex lock;
    std::condition_variable wake,done;
    unsigned epoch=0;
    int count=0,left=0;
    bool stop=false,prepare=false,full=false;
    Clock::time_point first[4],last[4];
    std::thread workers[4];

#ifdef INK_TAIL8
    Batch<EXTRA> *extra=nullptr;
    bool advance=false, fourth=false;
    Clock::time_point opened[4],closed[4];
#endif
    Team(Projection &x,Batch<50> &y,Batch<48> &z):a(x),b(y),c(z){
        for(int i=0;i<4;i++)workers[i]=std::thread([this,i]{loop(i);});
    }
    ~Team(){
        {std::lock_guard<std::mutex> g(lock);stop=true;}
        wake.notify_all();
        for(auto &t:workers)t.join();
    }
    void loop(int id){
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(4+id,&cpus);
        if(sched_setaffinity(0,sizeof cpus,&cpus))std::abort();
        unsigned seen=0;
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            wake.wait(g,[&]{return stop||seen!=epoch;});
            if(stop)return;
            seen=epoch;
            if(id>=count)continue;
            int lo=id*H/count,hi=(id+1)*H/count;
            g.unlock();
#ifdef INK_TAIL8
            if(fourth){
#ifdef INK_COLUMNS8
                windows.run(*extra,id,lo,hi,opened[id],closed[id]);
#else
                opened[id]=Clock::now();
                extra->fused<false>(lo,hi);
                closed[id]=Clock::now();
#endif
                g.lock();
                if(!--left)done.notify_one();
                continue;
            }
#endif
            first[id]=Clock::now();
            if(prepare){
                for(int i=id*207/4;i<(id+1)*207/4;i++){
                    if(i<109)a.t.activation((float*)a.ref.x->data+i*H,i);
                    else if(i<159)b.t.activation((float*)b.ref.x->data+(i-109)*H,i-109);
                    else c.t.activation((float*)c.ref.x->data+(i-159)*H,i-159);
                }
#ifdef INK_TAIL8
                if(extra)for(int i=id*EXTRA/4;i<(id+1)*EXTRA/4;i++)
                    extra->t.activation((float*)extra->ref.x->data+i*H,i);
#endif
            }else{
                if(full)a.fused<false>(lo,hi);
                b.fused<false>(lo,hi);
                c.fused<false>(lo,hi);
            }
            last[id]=Clock::now();
            g.lock();
            if(!--left){
#ifdef INK_TAIL8
                // The last worker releases the team without waking the S9 caller.
                if(advance && !prepare){
                    fourth=true;
                    left=count;
                    ++epoch;
                    wake.notify_all();
                    continue;
                }
#endif
                done.notify_one();
            }
        }
    }
    void start(int n,bool quant,bool all){
        std::lock_guard<std::mutex> g(lock);
        require(!left && (n==3||n==4) && H%(4*n)==0,"team");
        count=left=n;prepare=quant;full=all;++epoch;
        wake.notify_all();
    }
    void join(){
        std::unique_lock<std::mutex> g(lock);
        done.wait(g,[&]{return left==0;});
    }
};
}

#ifndef INK_GRAPH8
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live || std::string(argv[1])=="host","backend");
    require(!setenv("ROCKET_MM_NT","768",1) && ink_fit(6,256),"plan");
    std::cout<<std::setprecision(10);
    ggml_cpu_init();
    const std::string root=argv[2];
    Reference n(false,(root+"/npu.routed").c_str(),109);
    Reference g(false,(root+"/gpu.routed").c_str(),50);
    Reference c(false,(root+"/cpu.routed").c_str(),48);
    auto verify=[](Reference &r,const float *x){
        require(x && !memcmp(r.expected.data(),x,r.expected.size()*4),"oracle");
    };
    verify(n,n.run());verify(g,g.run());verify(c,c.run());
    Projection a(n,false,false);a.pack_cpu();active=&a;
    Batch<50> b(g,false,false);b.pack_cpu();
    Batch<48> d(c,false,false);d.pack_cpu();
    ink_mode='S';
    auto setup=Clock::now();
    Fold three(3,a,live);
    std::cout<<"setup "<<ms(setup)<<std::endl;
    std::vector<int32_t> part(8*plane);
    Team team(a,b,d);
#ifdef INK_TAIL8
#include "tail8.inc"
#else
    auto check=[&]{
        verify(n,a.result.data());verify(g,b.result.data());verify(c,d.result.data());
    };
    auto run=[&](int round,char mode,Fold &f){
        for(auto v:{&a.result,&b.result,&d.result})std::fill(v->begin(),v->end(),NAN);
        bool hybrid=mode!='A' && !f.disabled;
        bool serial=hybrid && mode=='S';
        int workers=hybrid && mode=='T'?3:4;
        double cpu=cpu_ms();
        auto start=Clock::now();
        auto offset=[&](Clock::time_point t){return std::chrono::duration<double,std::milli>(t-start).count();};
        team.start(4,true,true);team.join();
        double prep=offset(Clock::now()),begin=0,end=0;
        if(!serial)team.start(workers,false,!hybrid);
        if(hybrid){
            begin=offset(Clock::now());
            f.run(a,live,part.data(),true);
            end=offset(Clock::now());
        }
        if(serial)team.start(workers,false,false);
        team.join();
        double wall=offset(Clock::now());
        cpu=cpu_ms()-cpu;
        double first=offset(*std::min_element(team.first,team.first+workers));
        double last=offset(*std::max_element(team.last,team.last+workers));
        check();
        require(!hybrid || !f.disabled,"unexpected fallback");
        std::cout<<"match "<<round<<" "<<mode<<" "<<wall<<" "<<cpu<<" "<<prep
                 <<" "<<first<<" "<<last<<" "<<begin<<" "<<end<<std::endl;
    };
#endif
#ifdef INK_COLUMNS8
    const char *order[]={"ATCB","TBAC","BCTA","CABT"};
    const char *warm="ATBC";
    constexpr char recovery='C';
#else
    const char *order[]={"ASFT","STAF","TFSA","FATS"};
    const char *warm="ASTF";
    constexpr char recovery='T';
#endif
    for(char m:std::string(warm))run(0,m,three);
    {
        Fold rejected(3,a,live);
        run(0,recovery,rejected);
        a.result[0]=NAN;
        rejected.disabled=memcmp(a.result.data(),n.expected.data(),n.expected.size()*4)!=0;
        require(rejected.disabled,"reject");
        run(0,'R',rejected);run(0,'N',rejected);
        uint64_t before[2]{};
        g1w8_ledger(before);
        require(before[0]==(live?36:0) && before[1]==(live?216:0),"recovery ledger");
        std::cout<<"checked CPU recovery"<<std::endl;
    }
    for(int r=1;r<=(live?32:4);r++)
        for(char m:std::string(order[(r-1)%4]))run(r,m,three);
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    require(counts[0]==(live?900:0) && counts[1]==(live?5400:0),"ledger");
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
#endif
