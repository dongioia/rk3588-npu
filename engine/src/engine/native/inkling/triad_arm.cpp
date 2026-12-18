// SPDX-License-Identifier: AGPL-3.0-only
// Same three routed gate fixtures as triad.cpp. No device activity.
#define INKLING_TRIAD
#include "stream.cpp"
namespace {
struct Resident {
    Reference &ref;
    const int M,P;
    bool down=false;
    Tiles t;
    Vec result;
    explicit Resident(Reference &r):ref(r),M(r.M),P((M+3)&~3),t(false,P),result(M*H){
        for(int j=0;j<H;j++)t.weights(static_cast<char*>(r.w->data)+j*r.w->nb[1],j);
        pack_cpu();
        std::vector<int8_t>().swap(t.w);
        Vec().swap(t.sub);
        Vec().swap(t.block);
    }
#include "fused.inc"
    void run(){
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<M;i++)t.activation(static_cast<float*>(ref.x->data)+i*H,i);
        fused<false>();
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=2)return 2;
    ggml_cpu_init();
    std::string dir=argv[1];
    Reference n(false,(dir+"/npu.routed").c_str());
    Reference g(false,(dir+"/gpu.routed").c_str(),50);
    Reference c(false,(dir+"/cpu.routed").c_str(),48);
    auto start=Clock::now();
    Resident a(n),b(g),d(c);
    auto setup=ms(start);
    std::cout<<"setup "<<setup<<std::endl;
    for(char mode:std::string("GAGAAGGAAG")){
        const float *out[3];
        int i=0;
        start=Clock::now();
        for(auto p:{&a,&b,&d}){
            if(mode=='A'){p->run();out[i++]=p->result.data();}
            else out[i++]=p->ref.run();
        }
        auto elapsed=ms(start);
        i=0;
        for(auto p:{&a,&b,&d})
            require(!memcmp(out[i++],p->ref.expected.data(),p->result.size()*4),"oracle mismatch");
        std::cout<<"round "<<mode<<" "<<elapsed<<std::endl;
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
