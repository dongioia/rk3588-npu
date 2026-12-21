// SPDX-License-Identifier: AGPL-3.0-only
// One caller, one resident context per path. Nothing from the guard is timed.
    require(!mix_check(),"DPU links");
    ink_mode='D';
    Fold dpu(3,a,live);
    auto call=[&](char m,int round,Fold &device){
        ink_mode=m;
        std::fill(a.result.begin(),a.result.end(),NAN);
        Fold &f=m=='S'?triple:m=='C'?all:device;
        double cpu=cpu_ms();
        auto start=Clock::now();
        auto y=m=='A'?a.run(false,true,nullptr,true):f.run(a,live,part.data());
        double wall=ms(start);
        cpu=cpu_ms()-cpu;
        require(!f.disabled,"unexpected fallback");
        check(y);
        std::cout<<"match "<<round<<" "<<m<<" "<<wall<<" "<<cpu<<std::endl;
    };
    for(char m:std::string("ASCDD"))call(m,0,dpu);
    {
        Fold rejected(3,a,live);
        call('D',0,rejected);
        a.result[0]=NAN;
        rejected.disabled=memcmp(a.result.data(),n.expected.data(),n.expected.size()*4)!=0;
        require(rejected.disabled,"reject");
        for(int i=0;i<2;i++){
            std::fill(a.result.begin(),a.result.end(),NAN);
            check(rejected.run(a,live,part.data()));
        }
        uint64_t before[2]{};
        g1w8_ledger(before);
        require(before[0]==(live?39:0) && before[1]==(live?594:0),"recovery ledger");
        std::cout<<"checked CPU recovery"<<std::endl;
    }
    // Williams design. Each ordered pair occurs once per four rounds.
    const char *order[]={"ASDC","SCAD","CDSA","DACS"};
    for(int round=1;round<=(live?32:4);round++)
        for(char m:std::string(order[(round-1)%4]))call(m,round,dpu);
