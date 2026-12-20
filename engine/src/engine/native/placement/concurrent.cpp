// SPDX-License-Identifier: AGPL-3.0-only
#define INK_CONCURRENT
#include "bundled.cpp"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <iomanip>
#include <sched.h>

namespace {
// Only this worker may enter the K256 provider. The caller owns the other experts.
struct Lane {
    Projection &a;
    bool live;
    std::vector<int32_t> part;
    std::mutex lock;
    std::condition_variable cv;
    Fold *pending=nullptr;
    bool stop=false;
    std::exception_ptr error;
    Clock::time_point first,last;
    std::thread worker;
    Lane(Projection &p,bool hw):a(p),live(hw),part(8*plane),worker([this]{loop();}){}
    ~Lane(){
        {std::lock_guard<std::mutex> g(lock);stop=true;}
        cv.notify_one();
        worker.join();
    }
    void loop(){
        cpu_set_t cores;
        CPU_ZERO(&cores);
        for(int i=4;i<8;i++)CPU_SET(i,&cores);
        int rc=sched_setaffinity(0,sizeof cores,&cores);
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            cv.wait(g,[&]{return stop||pending;});
            if(stop)return;
            auto f=pending;
            g.unlock();
            try{
                require(!rc,"worker affinity");
                first=Clock::now();
                f->run(a,live,part.data(),true);
                last=Clock::now();
            }catch(...){error=std::current_exception();}
            g.lock();
            pending=nullptr;
            cv.notify_one();
        }
    }
    void submit(Fold &f){
        std::lock_guard<std::mutex> g(lock);
        require(!pending,"busy");
        pending=&f;
        cv.notify_one();
    }
    void wait(){
        std::unique_lock<std::mutex> g(lock);
        cv.wait(g,[&]{return !pending;});
        if(error)std::rethrow_exception(error);
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live || std::string(argv[1])=="host","backend");
    require(!setenv("ROCKET_MM_NT","768",1),"slice width");
    require(ink_fit(6,256)&&ink_fit(18,256),"plan");
    omp_set_max_active_levels(1);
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
    Gate clock_probe(n);
    Projection a(n,false,false);
    a.pack_cpu();
    active=&a;
    Batch<50> small(g,false,false);small.pack_cpu();
    Batch<48> last(c,false,false);last.pack_cpu();
    auto report=[](Fold &f,Clock::time_point start){
        auto elapsed=ms(start);
        size_t bytes=0;
        for(auto p:f.dev.packs)if(p)bytes+=g1w8_rocket_i8_weights_bytes(p);
        std::cout<<"setup "<<f.batch<<" "<<elapsed<<" "<<bytes<<std::endl;
    };
    auto t=Clock::now();
    Fold nine(9,a,live);report(nine,t);
    t=Clock::now();
    Fold three(3,a,live);report(three,t);
    Lane lane(a,live);
    for(int r=0;r<(live?31:2);r++){
        for(char m:std::string(r%2?"FETSPLCA":"ACLPSTEF")){
            for(auto v:{&a.result,&small.result,&last.result})std::fill(v->begin(),v->end(),NAN);
            bool hybrid=m!='A'&&m!='C',parallel=m=='P'||m=='T'||m=='F';
            int workers=(m=='E'||m=='F')?3:4;
            auto start=Clock::now();
            auto offset=[&](Clock::time_point x){return std::chrono::duration<double,std::milli>(x-start).count();};
#pragma omp parallel for num_threads(4) schedule(static)
            for(int i=0;i<207;i++){
                if(i<109)a.t.activation((float*)n.x->data+i*H,i);
                else if(i<159)small.t.activation((float*)g.x->data+(i-109)*H,i-109);
                else last.t.activation((float*)c.x->data+(i-159)*H,i-159);
            }
            double prep=offset(Clock::now());
            if(hybrid){
                lane.submit(m=='S'||m=='T'?three:nine);
                if(!parallel)lane.wait();
            }
            double begin=offset(Clock::now());
            if(m=='A'){
                a.fused<false>();small.fused<false>();last.fused<false>();
            }else{
#pragma omp parallel num_threads(workers)
                {
                    int id=omp_get_thread_num(),nth=omp_get_num_threads();
                    if(nth!=workers)std::abort();
                    int lo=id*H/nth,hi=(id+1)*H/nth;
                    if(!hybrid)a.fused<false>(lo,hi);
                    small.fused<false>(lo,hi);
                    last.fused<false>(lo,hi);
                }
            }
            double end=offset(Clock::now());
            if(parallel)lane.wait();
            double total=offset(Clock::now());
            verify(n,a.result.data());verify(g,small.result.data());verify(c,last.result.data());
            std::cout<<"match "<<r<<" "<<m<<" "<<total<<" "<<prep<<" "<<begin<<" "<<end
                     <<" "<<(hybrid?offset(lane.first):0)<<" "<<(hybrid?offset(lane.last):0)
                     <<" "<<(parallel?total-end:0)<<std::endl;
        }
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    require(counts[0]==(live?930:0)&&counts[1]==(live?10044:0),"ledger");
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
