// SPDX-License-Identifier: AGPL-3.0-only
// One caller and three stripes. Each submission must return successfully
// before CPU workers can use the corresponding window.
struct ColumnWindows {
    std::mutex lock;
    std::condition_variable changed;
    unsigned submitted[3]{};
    bool emulated=false;
    int width=0;
    Clock::time_point paused[4],resumed[4];

    void reset(char mode,bool live){
        std::lock_guard<std::mutex> guard(lock);
        width=mode=='B'?192:mode=='C'?288:0;
        emulated=!live;
        for(auto &mask:submitted)mask=0;
    }
    void mark(int wave,int worker){
        if(!width || !wave || (worker==3)!=emulated)return;
        std::lock_guard<std::mutex> guard(lock);
        unsigned bits=emulated?7u:1u<<worker;
        if(submitted[wave]&bits)std::abort();
        submitted[wave]|=bits;
        if(submitted[wave]==7)changed.notify_all();
    }
    // If submission fails, release both waits and discard the whole group.
    void cancel(){
        std::lock_guard<std::mutex> guard(lock);
        submitted[1]=submitted[2]=7;
        changed.notify_all();
    }
    void wait(int wave){
        std::unique_lock<std::mutex> guard(lock);
        if(!changed.wait_for(guard,std::chrono::seconds(2),
                            [&]{return submitted[wave]==7;}))std::abort();
    }
    void run(Batch<EXTRA> &extra,int id,int lo,int hi,
             Clock::time_point &opened,Clock::time_point &closed){
        if(width){
            wait(1);
            opened=Clock::now();
            extra.fused<false>(lo,lo+width);
            paused[id]=Clock::now();
            wait(2);
            resumed[id]=Clock::now();
            lo+=width;
        }else opened=Clock::now();
        extra.fused<false>(lo,hi);
        closed=Clock::now();
    }
    void report(Clock::time_point origin,const Clock::time_point *opened,
                const Clock::time_point *closed,Marks (&waves)[3][4]){
        if(!width)return;
        auto ready=[&](int w){
            if(emulated)return waves[w][3].t[1];
            return std::max({waves[w][0].t[1],waves[w][1].t[1],waves[w][2].t[1]});
        };
        std::cout<<" "<<width;
        for(int i=0;i<4;i++){
            require(ready(1)<=opened[i] && opened[i]<paused[i] &&
                    paused[i]<=resumed[i] && ready(2)<=resumed[i] &&
                    resumed[i]<closed[i],"column windows");
            for(auto stamp:{opened[i],paused[i],resumed[i],closed[i]})
                std::cout<<" "<<std::chrono::duration<double,std::milli>(stamp-origin).count();
        }
    }
} windows;
