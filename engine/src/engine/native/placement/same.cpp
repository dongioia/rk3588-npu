// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_TRIAD
#include "stream.cpp"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
namespace {
#include "integer_queue.inc"
struct Gate:IntegerQueue{
    Reference &ref;
    Tiles t;
    Gate(Reference &r):IntegerQueue(r.M,H,groups,2),ref(r),t(false,r.M){
        auto w=static_cast<int32_t*>(ptr[1]);
        for(int j=0;j<H;j++){
            t.weights((char*)r.w->data+j*r.w->nb[1],j);
            for(int g=0;g<72;g++){
                for(int k=0;k<8;k++)memcpy(w+(g*8+k)*H+j,&t.w[(g*H+j)*32+4*k],4);
                memcpy(w+(576+g)*H+j,&t.sub[j*72+g],4);
            }
            for(int b=0;b<9;b++)memcpy(w+(648+b)*H+j,&t.block[j*9+b],4);
        }
    }
    void prepare(){
        auto x=static_cast<int32_t*>(ptr[0]);
        for(int i=0;i<ref.M;i++){
            t.activation((float*)ref.x->data+i*H,i);
            for(int b=0;b<9;b++)memcpy(x+ref.M*576+i*9+b,&t.act[i*72+8*b],4);
        }
        memcpy(x,t.a.data(),t.a.size());
        memcpy(x+ref.M*585,&ref.factor,4);
    }
};
}
#include "batch.inc"
#include <omp.h>
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    bool live=std::string(argv[1])=="rocket";
    require(live || std::string(argv[1])=="host","backend");
    ggml_cpu_init();
    const std::string root=argv[2];
    Reference n(false,(root+"/npu.routed").c_str(),109);
    Reference g(false,(root+"/gpu.routed").c_str(),50);
    Reference c(false,(root+"/cpu.routed").c_str(),48);
    auto verify=[](Reference &r,const float *x){
        require(x && !memcmp(r.expected.data(),x,r.expected.size()*4),"oracle");
    };
    verify(n,n.run());verify(g,g.run());verify(c,c.run());
    Gate full(n),side(g);
    Projection a(n,false,live);
    a.pack_cpu();
    Batch<50> small(g,false,false);small.pack_cpu();
    Batch<48> last(c,false,false);last.pack_cpu();
    std::vector<int32_t> part(plane*8);
    auto rocket=[&](){return a.run(live,true,part.data(),!live);};
    auto arm=[&](){return a.run(false,true,nullptr,true);};
    auto vk=[](Gate &v){v.prepare();v.submit_work();v.finish_work();return (const float*)v.ptr[2];};
    omp_set_max_active_levels(1);
    for(int round=0;round<9;round++){
        for(char m:std::string(round%2?"PSDBNVAC":"CAVNBDSP")){
            const float *x=nullptr,*y=nullptr,*z=nullptr;
            double wait=0;
            const auto t=Clock::now();
            switch(m){
            case 'C':x=n.run();break;
            case 'A':x=arm();break;
            case 'V':x=vk(full);break;
            case 'N':x=rocket();break;
            case 'B':x=arm();y=small.run(false,true,nullptr,true);z=last.run(false,true,nullptr,true);break;
            case 'D':side.prepare();side.submit_work();x=arm();z=last.run(false,true,nullptr,true);
                {auto j=Clock::now();side.finish_work();wait=ms(j);}y=(const float*)side.ptr[2];break;
            case 'S':x=rocket();y=vk(side);z=last.run(false,true,nullptr,true);break;
            case 'P':{
                side.prepare();side.submit_work();
                for(int i=0;i<48;i++)last.t.activation((float*)c.x->data+i*H,i);
                std::exception_ptr error;
#pragma omp parallel num_threads(4)
                {
                    int id=omp_get_thread_num();
                    if(id==0){try{x=rocket();}catch(...){error=std::current_exception();}}
                    else last.fused<false>((id-1)*768,id*768);
                }
                auto j=Clock::now();side.finish_work();wait=ms(j);
                if(error)std::rethrow_exception(error);
                y=(const float*)side.ptr[2];z=last.result.data();break;}
            }
            double elapsed=ms(t);
            verify(n,x);
            if(m=='B'||m=='D'||m=='S'||m=='P'){verify(g,y);verify(c,z);}
            std::cout<<"match "<<round<<" "<<m<<" "<<elapsed<<" "<<wait<<std::endl;
        }
    }
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    require(counts[0]==(live?9*3*3*groups:0)&&counts[1]==counts[0],"ledger");
    std::cout<<"ledger "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
