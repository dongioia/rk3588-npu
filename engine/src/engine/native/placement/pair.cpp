// SPDX-License-Identifier: AGPL-3.0-only
#define main same_main
#include "same.cpp"
#undef main
int main(int argc,char **argv)try{
    if(argc!=2)return 2;
    ggml_cpu_init();
    const std::string root=argv[1];
    Reference n(false,(root+"/npu.routed").c_str(),109);
    Reference g(false,(root+"/gpu.routed").c_str(),50);
    Reference c(false,(root+"/cpu.routed").c_str(),48);
    Projection a(n,false,false);
    a.pack_cpu();
    Batch<48> last(c,false,false);last.pack_cpu();
    Gate side(g);
    omp_set_max_active_levels(1);
    for(int round=0;round<=32;round++){
        for(char m:std::string(round%2?"DS":"SD")){
            const auto t=Clock::now();
            side.prepare();
            side.submit_work();
            const auto launch=ms(t);
            if(m=='S')side.finish_work();
            auto start=Clock::now();
            auto x=a.run(false,true,nullptr,true);
            auto z=last.run(false,true,nullptr,true);
            const auto cpu=ms(start);
            auto join=Clock::now();
            if(m=='D')side.finish_work();
            auto tail=ms(join);
            auto elapsed=ms(t);
            require(!memcmp(x,n.expected.data(),n.expected.size()*4) &&
                    !memcmp(z,c.expected.data(),c.expected.size()*4) &&
                    !memcmp(side.ptr[2],g.expected.data(),g.expected.size()*4),"oracle");
            std::cout<<"pair "<<round<<" "<<m<<" "<<elapsed<<" "<<launch<<" "<<cpu<<" "<<tail<<std::endl;
        }
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
