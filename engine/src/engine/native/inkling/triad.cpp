// SPDX-License-Identifier: AGPL-3.0-only
// Single-shot qualification tool. See TRIAD.md for methods and references.
#define INKLING_TRIAD
#include "stream.cpp"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
#include <future>
#include <thread>


namespace {
#include "integer_queue.inc"
struct Mali:IntegerQueue {
    Reference &ref;
    Tiles t;
    Vec result, factors=Vec(H*groups), super=Vec(H*9);
    explicit Mali(Reference &r):IntegerQueue(r.M,H,groups),ref(r),t(false,r.M),result(r.M*H){
        for(int j=0;j<H;j++)t.weights((char*)r.w->data+j*r.w->nb[1],j);
        for(int j=0;j<H;j++){
            for(int g=0;g<groups;g++)factors[g*H+j]=t.sub[j*groups+g];
            for(int b=0;b<9;b++)super[b*H+j]=t.block[j*9+b];
        }
        for(int g=0;g<groups;g++)for(int k=0;k<8;k++)for(int j=0;j<H;j++)
            memcpy((char*)ptr[1]+4*((g*8+k)*H+j),&t.w[(g*H+j)*width+4*k],4);
    }
    void run(Clock::time_point epoch){
        for(int i=0;i<ref.M;i++)t.activation((float*)ref.x->data+i*H,i);
        memcpy(ptr[0],t.a.data(),t.a.size());
        dispatch(epoch);
        // Contiguous columns permit four exact ARM reductions at once.
        const auto dots=static_cast<const int32_t*>(ptr[2]);
        const int stride=ref.M*H;
#pragma omp parallel for num_threads(2) schedule(static)
        for(int i=0;i<ref.M;i++){
            for(int j=0;j<H;j+=4){
                const int pos=i*H+j;
                float32x4_t sum{};
                for(int g=0;g<groups;g+=8){
                    float32x4_t pair[2]{};
                    for(int u=g;u<g+8;u++){
                        auto d=vcvtq_f32_s32(vld1q_s32(dots+u*stride+pos));
                        pair[u%2]=vfmaq_f32(pair[u%2],d,vld1q_f32(&factors[u*H+j]));
                    }
                    auto scale=vmulq_n_f32(vld1q_f32(&super[g/8*H+j]),t.act[i*groups+g]);
                    sum=vfmaq_f32(sum,vaddq_f32(pair[0],pair[1]),scale);
                }
                vst1q_f32(&result[pos],vmulq_n_f32(vmulq_n_f32(sum,0.5f),ref.factor));
            }
        }
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool rocket=std::string(argv[1])=="rocket";
    require(rocket || std::string(argv[1])=="host","mode");
    ggml_cpu_init();
    std::string dir=argv[2],out=argv[3];
    Reference n(false,(dir+"/npu.routed").c_str());
    Reference g(false,(dir+"/gpu.routed").c_str(),50);
    Reference c(false,(dir+"/cpu.routed").c_str(),48);
    auto verify=[](Reference &r,const float *p){
        require(!memcmp(r.expected.data(),p,r.expected.size()*4),"oracle mismatch");
    };
    for(auto r:{&n,&g,&c})verify(*r,r->run());
    auto begin=Clock::now();
    Mali gpu(g);
    std::cout<<"gpu_setup "<<ms(begin)<<std::endl;
    begin=Clock::now();
    Projection np(n,false,rocket);
    np.pack_cpu();
    std::vector<int32_t> partial(plane*8);
    std::cout<<"first_setup "<<ms(begin)<<std::endl;
    const float *res[3]{};
    // G: same GGML operation per expert. S and P use identical devices.
    // Warm up serially, then balance serial and parallel ordering.
    for(char mode:std::string("SGSPPSGGSPPSG")){
        double start[3]{},end[3]{};
        auto epoch=Clock::now();
        auto run=[&](int i){
            start[i]=ms(epoch);
            if(i==0)res[0]=np.run(rocket,true,partial.data(),!rocket);
            if(i==1){gpu.run(epoch);res[1]=gpu.result.data();}
            if(i==2)res[2]=c.run();
            end[i]=ms(epoch);
        };
        if(mode=='G'){
            res[0]=n.run();res[1]=g.run();res[2]=c.run();
        }else if(mode=='S'){
            run(0);run(1);run(2);
        }else{
            auto a=std::async(std::launch::async,run,0);
            auto b=std::async(std::launch::async,run,1);
            run(2);a.get();b.get();
        }
        double elapsed=ms(epoch);
        verify(n,res[0]);verify(g,res[1]);verify(c,res[2]);
        std::cout<<"round "<<mode<<" "<<elapsed;
        if(mode!='G'){
            for(int i=0;i<3;i++)std::cout<<" "<<start[i]<<" "<<end[i];
            std::cout<<" "<<gpu.wait_start<<" "<<gpu.wait_end;
            const char *names[]={"npu","gpu","cpu"};
            int rows[]={109,50,48};
            if(mode=='P')for(int i=0;i<3;i++){
                std::ofstream f(out+"/"+names[i]+".f32",std::ios::binary);
                f.write((char*)res[i],rows[i]*H*4);
                f.close();require(f.good(),"save projection");
            }
        }
        std::cout<<std::endl;
    }
    uint64_t counts[2]{};
#ifdef INKLING_ROCKET
    g1w8_ledger(counts);
#endif
    require(counts[0]==(rocket?9*3*groups:0) && counts[0]==counts[1],"ledger");
    std::cout<<"jobs "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
