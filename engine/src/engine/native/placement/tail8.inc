// SPDX-License-Identifier: AGPL-3.0-only
// F keeps the original three experts. A, S and T each include the fourth.
    Reference e(false,(root+"/extra.routed").c_str(),EXTRA);
    verify(e,e.run());
    Batch<EXTRA> extra(e,false,false);
    extra.pack_cpu();
    auto run=[&](int round,char mode,Fold &f){
        for(auto v:{&a.result,&b.result,&d.result,&extra.result})
            std::fill(v->begin(),v->end(),NAN);
        bool hybrid=mode!='A' && !f.disabled;
        team.extra=mode=='F'?nullptr:&extra;
        team.advance=team.extra && mode!='S';
        team.fourth=false;
#ifdef INK_COLUMNS8
        windows.reset(mode,live);
#endif
        for(auto &wave:timeline)for(auto &worker:wave)worker=Marks{};
        double cpu=cpu_ms();
        auto start=Clock::now();
        auto offset=[&](Clock::time_point t){
            return std::chrono::duration<double,std::milli>(t-start).count();
        };
        team.start(4,true,true);team.join();
        double prep=offset(Clock::now()),begin=0,end=0;
        team.start(4,false,!hybrid);
        if(hybrid){
            begin=offset(Clock::now());
            f.run(a,live,part.data(),true);
            end=offset(Clock::now());
        }
        team.join();
        if(mode=='S'){
            team.fourth=true;
            team.start(4,false,false);
            team.join();
        }
        double wall=offset(Clock::now());
        cpu=cpu_ms()-cpu;
        double first=offset(*std::min_element(team.first,team.first+4));
        double last=offset(*std::max_element(team.last,team.last+4));
        double opened=0,closed=0;
        if(team.extra){
            verify(e,extra.result.data());
            opened=offset(*std::min_element(team.opened,team.opened+4));
            closed=offset(*std::max_element(team.closed,team.closed+4));
            require(opened>=last && (mode!='S'||opened>=end),"fourth start");
        }
        verify(n,a.result.data());verify(g,b.result.data());verify(c,d.result.data());
        require(!hybrid || !f.disabled,"unexpected fallback");
        std::cout<<"match "<<round<<" "<<mode<<" "<<wall<<" "<<cpu<<" "<<prep
                 <<" "<<first<<" "<<last<<" "<<begin<<" "<<end<<" "<<opened<<" "<<closed;
        if(live && hybrid){
            double previous=begin;
            for(auto &wave:timeline){
                double lo=offset(wave[3].t[0]),hi=offset(wave[3].t[1]);
                require(previous<=lo && lo<hi && hi<=end,"wave bounds");
                std::cout<<" "<<lo<<" "<<hi;
                for(int w=0;w<3;++w){
                    double prev=lo;
                    for(auto stamp:wave[w].t){
                        double t=offset(stamp);
                        require(prev<=t && t<=hi,"phase bounds");
                        std::cout<<" "<<t;
                        prev=t;
                    }
                }
                previous=hi;
            }
        }
#ifdef INK_COLUMNS8
        windows.report(start,team.opened,team.closed,timeline);
#endif
        std::cout<<std::endl;
    };
