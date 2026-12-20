// SPDX-License-Identifier: AGPL-3.0-only
#include "llama.h"
#include "pair_core.inc"
#include <dlfcn.h>
#include <map>
#include <fstream>
#include <ctime>
#include <type_traits>
#include "mixed.inc"
static bool enable_mixed=false;
struct Bank {
    std::vector<Factors> factors;
    unsigned slot=0;
    bool ready=false;
    std::vector<int> staged;
};
static std::map<int,unsigned> used;
static char route='R';
static uint64_t copied,uploaded;
static unsigned banks(int width){
    switch(width){
        case 17920:return 28;
        case 6144:return 12;
        case 18432:return 32;
        case 12288:return 24;
        case 20480:return 34;
        default:throw std::runtime_error("unknown width");
    }
}

// One process per model. No graph pointers survive the model.
static std::map<int,std::unique_ptr<IntegerQueue>> queues;
static std::map<std::pair<const void*,const void*>,Bank> slots;
static bool reject=false,failed=false;
static int dispatched,host;
using Tensor=const ggml_tensor*;
static int project(Tensor a,Tensor b,const void *input,float *left,float *right) {
    if(failed)return 0;
    int k=a->ne[0],n=a->ne[1];
    bool ink=k!=1536;
    int width=n+b->ne[1];
    bool mixed=enable_mixed && k==2304 && width==6144 &&
               supported(a->type) && supported(b->type);
    int key=mixed?-width:width;
    auto ta=ggml_get_type_traits_cpu(a->type);
    auto tb=ggml_get_type_traits_cpu(b->type);
    if(!ta || !tb || !ta->vec_dot || !tb->vec_dot || ta->vec_dot_type!=tb->vec_dot_type ||
       (ta->vec_dot_type!=GGML_TYPE_Q8_K && ta->vec_dot_type!=GGML_TYPE_Q8_0))return 0;
    auto quant=ggml_get_type_traits_cpu(ta->vec_dot_type)->from_float;
    if(!quant)return 0;
    alignas(64) unsigned char q[4096];
    if(ggml_row_size(ta->vec_dot_type,k)>sizeof(q))return 0;
    quant((const float*)input,q,k);
    if(!mixed && (a->type!=b->type || a->type!=(ink?GGML_TYPE_Q8_0:GGML_TYPE_Q4_K))){
        // Mixed types can share one activation only with matching dot formats.
        for(int j=0;j<n;j++)
            ta->vec_dot(k,left+j,0,(char*)a->data+j*a->nb[1],0,q,0,1);
        for(int j=0;j<b->ne[1];j++)
            tb->vec_dot(k,right+j,0,(char*)b->data+j*b->nb[1],0,q,0,1);
        ++host;
        return 1;
    }
    try{
        auto &queue=queues[key];
        if(!queue)queue=std::make_unique<IntegerQueue>(1,width,mixed?80:ink?k/32:50,mixed?24:banks(width));
        auto &bank=slots[{a->data,b->data}];
        size_t words=width*(mixed?720:ink?9*k/32:252);
        require(4*words==queue->pitch,"descriptor size");
        unsigned slot=0;
        if(route=='R'){
            if(!bank.slot)bank.slot=++used[key];
            slot=bank.slot;
        }
        if((slot && !bank.ready) || (!slot && bank.staged.empty())){
            if(!slot)bank.staged.resize(words);
            if(mixed)bank.factors.resize(9*width);
            auto dst=slot?queue->weight(slot):bank.staged.data();
            for(int j=0;j<width;j++){
                auto w=j<n?a:b;
                auto src=(const char*)w->data+(j<n?j:j-n)*w->nb[1];
                if(mixed)pack_mixed(w->type,src,dst+j,bank.factors.data()+9*j);
                else if(ink)pack8((const block_q8_0*)src,dst+j,width,k/32);
                else pack4((const block_q4_K*)src,dst+j,width);
            }
            if(slot){bank.ready=true;uploaded+=words*4;}
        }
        if(!slot){
            memcpy(queue->weight(0),bank.staged.data(),words*4);
            copied+=words*4;
        }
        queue->cmd=queue->recorded[slot];
        auto x=(int*)queue->ptr[0];
        if(mixed){
            for(int r=0;r<9;r++){
                const auto &v=((const block_q8_K*)q)[r];
                memcpy(x+73*r,v.qs,256);
                for(int g=0;g<8;g++)x[73*r+64+g]=v.bsums[2*g]+v.bsums[2*g+1];
            }
        }else if(ink)pack8((block_q8_0*)q,x,1,k/32);
        else pack_input((block_q8_K*)q,x);
        queue->submit_work();
        queue->finish_work();
        ++dispatched;
        if(reject){failed=true;return 0;}
        if(mixed){
            auto out=static_cast<const int*>(queue->ptr[2]);
            for(int j=0;j<width;j++){
                auto w=j<n?a:b;
                (j<n?left:right)[j%n]=reduce_mixed(w->type,(const block_q8_K*)q,
                                                  out+j,bank.factors.data()+9*j);
            }
        }else if(ink){
            memcpy(left,queue->ptr[2],n*4);
            memcpy(right,(float*)queue->ptr[2]+n,(width-n)*4);
        }else{
            auto sums=(int*)queue->ptr[2];
            auto act=(block_q8_K*)q;
            for(int j=0;j<width;j++){
                auto w=j<n?a:b;
                auto block=(const block_q4_K*)((char*)w->data+(j<n?j:j-n)*w->nb[1]);
                float y=0;
                for(int r=0;r<6;r++){
                    float mn=act[r].d*ggml_fp16_to_fp32(block[r].data.data.dmin);
                    float d=act[r].d*ggml_fp16_to_fp32(block[r].data.data.d);
                    y=std::fma(-mn,float(sums[4*r*n+j]),y);
                    y=std::fma(d,float(sums[(4*r+2)*n+j]),y);
                }
                (j<n?left:right)[j%n]=y;
            }
        }
        return 1;
    }catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());failed=true;return 0;}
}

#include "requests.inc"
int main(int argc,char **argv){
    require(argc==3 || argc==4 || (argc==5 && std::string(argv[2])=="lxask" && std::string(argv[4])=="prefix"),"model and expected path");
    auto install=(void(*)(decltype(&project)))dlsym(RTLD_DEFAULT,"install_pair");
    require(install,"private CPU library");
    auto load_start=Stamp::now();
    llama_backend_init();
    auto p=llama_model_default_params();
    p.n_gpu_layers=0;
    p.use_extra_bufts=false;
    p.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto model=llama_model_load_from_file(argv[1],p);
    require(model,"model");
    auto cp=llama_context_default_params();
    cp.n_ctx=2048;cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=4;
    auto ctx=llama_init_from_model(model,cp);
    require(ctx,"context");
    if(argc==5){
        auto load=Stamp::now()-load_start;
        printf("startup %lu %lu\n",load.wall,load.cpu);
    }
    int nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
    enable_mixed=std::string(argv[2])=="ista-mixed";
    bool cpu=std::string(argv[2])=="ista";
    if(argc>=4) requests(model,ctx,argv[2],argv[3],install,argc==5);
    else for(int seed:{31,111}){
        std::vector<float> ref;
        for(int mode=0;mode<=(cpu || seed==31?1:3);mode++){
            install(mode?project:nullptr);
            reject=mode==2;
            host=dispatched=0;
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_token id=seed;
            for(int step=0;step<2;step++){
                require(!llama_decode(ctx,llama_batch_get_one(&id,1)),"forward");
                auto v=llama_get_logits_ith(ctx,-1);
                require(v && std::all_of(v,v+nv,[](float x){return std::isfinite(x);}),"logits");
                if(!mode)ref.insert(ref.end(),v,v+nv);
                else require(!memcmp(v,ref.data()+step*nv,4*nv),"logit mismatch");
                id=std::max_element(v,v+nv)-v;
            }
            if(mode==1)require(!failed && (cpu?host>0:dispatched>0),"missing pairs");
            if(mode>=2)require(failed && dispatched==(mode==2),"recovery");
            printf("verified %s %d %d %d %d %d\n",argv[2],seed,mode,2*nv,dispatched,host);
            fflush(stdout);
        }
    }
    install(nullptr);
    queues.clear();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
