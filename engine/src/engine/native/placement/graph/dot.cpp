// SPDX-License-Identifier: AGPL-3.0-only
#include <vulkan/vulkan.h>
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <chrono>
#include <stdexcept>
#include <omp.h>
#include "dot_model.inc"
#include "triad.h"
#include "dot.h"
#include "tile.h"
#include "compact.h"

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void require(bool v,const char *s){if(!v)throw std::runtime_error(s);}
#define INKLING_PLACE
#include "dot_queue.inc"

constexpr int K=2560,B=K/32;
using Tensor=const ggml_tensor*;
#ifndef SPLIT_GRAPH
struct Pair {
    int width;
    std::vector<block_q8_0> w;
    std::vector<std::vector<float>> inputs;
};
static Pair gemma{20480},ffn{18432},attention{12288};
static int capture(Tensor a,Tensor b,const void *x,float *,float *){
    int width=a->ne[1]+b->ne[1];
    Pair &p=width==gemma.width?gemma:width==ffn.width?ffn:attention;
    if(strncmp(a->name,"blk.0.",6))return 0;
    check(width==p.width && a->ne[0]==K && b->ne[0]==K,"shape");
    if(p.w.empty()){
        for(auto t:{a,b}){
            check(t->type==GGML_TYPE_Q8_0 && ggml_is_contiguous(t),"weight");
            auto data=static_cast<const block_q8_0*>(t->data);
            p.w.insert(p.w.end(),data,data+t->ne[1]*B);
        }
        printf("capture %d %s %s\n",width,a->name,b->name);
    }
    auto v=static_cast<const float*>(x);
    p.inputs.emplace_back(v,v+K);
    return 0; // Always let GGML produce the actual graph output.
}
static void extract(const char *file){
    Graph g(file,false);
    auto install=reinterpret_cast<void (*)(decltype(&capture))>(dlsym(RTLD_DEFAULT,"install_pair"));
    check(install,"capture hook");
    for(auto &text:prompts){
        llama_memory_clear(llama_get_memory(g.ctx),true);
        llama_token ids[128];
        int n=llama_tokenize(g.vocab,text.data(),text.size(),ids,128,true,false);
        check(n>1 && !llama_decode(g.ctx,llama_batch_get_one(ids,n)),"prompt");
        auto s=llama_sampler_init_greedy();
        auto id=llama_sampler_sample(s,g.ctx,-1);
        llama_sampler_free(s);
        install(capture);
        check(!llama_decode(g.ctx,llama_batch_get_one(&id,1)),"decode");
        install(nullptr);
    }
}
#endif
static void pack(const block_q8_0 *w,int *dst,int stride){
    for(int b=0;b<B;b++){
        for(int i=0;i<8;i++)memcpy(dst+(9*b+i)*stride,w[b].qs+4*i,4);
        float scale=ggml_fp16_to_fp32(w[b].d);
        memcpy(dst+(9*b+8)*stride,&scale,4);
    }
}
// Group words by output column. Keep all original FP16 scale bits.
static void compact(const block_q8_0 *w,int *dst,int n,int j){
    for(int g=0;g<B;g++){
        for(int h=0;h<2;h++)memcpy(dst+4*((2*g+h)*n+j),w[g].qs+16*h,16);
        auto scale=dst+4*((2*B+g/8)*n+j);
        memcpy(reinterpret_cast<char*>(scale)+2*(g%8),&w[g].d,2);
    }
}
#ifdef SPLIT_GRAPH
#include "split.inc"
#else
struct Path {
    int kind,count;
    std::unique_ptr<IntegerQueue> queue;
    Path(const Pair &p,int type,int percent):kind(type),count(p.width*percent/100){
        if(!count)return;
        auto t=Time::now();
        queue=std::make_unique<IntegerQueue>(1,count,B,1,kind);
        auto start=Time::now();
        #pragma omp parallel for schedule(static) num_threads(4)
        for(int j=0;j<count;j++){
            auto dst=static_cast<int*>(queue->ptr[1]);
            if(kind>=3)compact(&p.w[j*B],dst,count,j);
            else pack(&p.w[j*B],dst+j,count);
        }
        auto end=Time::now();
        printf("setup %d %d %d %ld %ld %ld\n",p.width,kind,count,(start-t).wall,(end-start).wall,(end-start).cpu);
    }
};
static void bench(const Pair &p,bool cpuOnly){
    check(p.inputs.size()==2 && p.w.size()==size_t(p.width)*B,"both inputs");
    auto traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    auto quant=ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float;
    std::vector<Path> paths;
    paths.emplace_back(p,-1,0);
    if(!cpuOnly){
        paths.emplace_back(p,0,100);
        for(int kind:{1,2,3})for(int pc:{25,50,75,100})paths.emplace_back(p,kind,pc);
        for(int pc:{25,50,75})paths.emplace_back(p,4,pc);
    }
    block_q8_0 act[B];
    std::vector<float> out(p.width);
    for(int i=0;i<2;i++){
        std::vector<float> ref(p.width);
        auto single=[&](int j,float *y){
            traits->vec_dot(K,y+j,0,&p.w[j*B],0,act,0,1);
        };
        quant(p.inputs[i].data(),act,K);
        for(int j=0;j<p.width;j++)single(j,ref.data());
        for(float f:ref)check(std::isfinite(f),"finite");
        for(int r=0;r<=(cpuOnly?0:30);r++)for(int u=0;u<int(paths.size());u++){
            int idx=((r+1)/2+(r%2?u:int(paths.size())-1-u))%paths.size();
            auto &path=paths[idx];
            auto q=path.queue.get();
            int start=path.count;
            std::fill(out.begin(),out.end(),NAN);
            auto t=Time::now();
            quant(p.inputs[i].data(),act,K);
            if(q)pack(act,static_cast<int*>(q->ptr[0]),1);
            auto ready=Time::now();
            if(q)q->submit_work();
            auto sent=Time::now();
            if(start<p.width){
                #pragma omp parallel for schedule(static) num_threads(path.kind==4?2:4)
                for(int j=start;j<p.width;j++)single(j,out.data());
            }
            auto join=Time::now();
            if(q)q->finish_work();
            auto done=Time::now();
            if(q)memcpy(out.data(),q->ptr[2],4*start);
            auto end=Time::now();
            check(!memcmp(out.data(),ref.data(),p.width*4),"pair mismatch");
            printf("pair %d %d %d %d %d %ld %ld %ld %ld %ld %ld %ld\n",
                p.width,i,r,path.kind,start,(ready-t).wall,(sent-ready).wall,(join-sent).wall,
                (done-join).wall,(end-done).wall,(end-t).wall,(end-t).cpu);
        }
    }
}
int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    check(argc==4,"model label cpu|gpu");
    bool cpu=std::string(argv[3])=="cpu";
    check(cpu||std::string(argv[3])=="gpu","mode");
    omp_set_dynamic(0);
    llama_backend_init();
    extract(argv[1]);
    if(std::string(argv[2])=="gemma")bench(gemma,cpu);
    else {bench(ffn,cpu);bench(attention,cpu);}
    llama_backend_free();
    puts("identity");
}
#endif
