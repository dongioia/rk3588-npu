// SPDX-License-Identifier: AGPL-3.0-only
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "dot_model.inc"

static std::ofstream out;
static bool seen;
static int capture(int phase,const ggml_tensor *a,const ggml_tensor *b,
                   const void *input,float *,float *){
    if(phase!=-1 || seen)return 0;
    auto w=strstr(a->name,".ffn_gate.weight")?a:b;
    int k=w->ne[0];
    check(strstr(w->name,"blk.0.ffn_gate.weight") && w->type==GGML_TYPE_Q8_0 &&
          ggml_is_contiguous(w) && w->ne[1]>=1152,"gate");
    out.write(static_cast<const char*>(input),4*k);
    out.write(static_cast<const char*>(w->data),1152*(k/32)*sizeof(block_q8_0));
    check(out.good(),"write");
    seen=true;
    return 0;
}
int main(int argc,char **argv){
    check(argc==3,"model and destination");
    llama_backend_init();
    {
        Graph g(argv[1],false);
        auto install=reinterpret_cast<void (*)(decltype(&capture))>(dlsym(RTLD_DEFAULT,"install_pair"));
        check(install,"pair hook");
        out.open(argv[2],std::ios::binary);
        for(auto &text:prompts){
            llama_memory_clear(llama_get_memory(g.ctx),true);
            llama_token ids[128];
            int n=llama_tokenize(g.vocab,text.data(),text.size(),ids,128,true,false);
            check(n>0 && n<=128 && !llama_decode(g.ctx,llama_batch_get_one(ids,n)),"prompt");
            auto sampler=llama_sampler_init_greedy();
            auto next=llama_sampler_sample(sampler,g.ctx,-1);
            llama_sampler_free(sampler);
            seen=false;
            install(capture);
            check(!llama_decode(g.ctx,llama_batch_get_one(&next,1)) && seen,"step");
            install(nullptr);
        }
        out.close();check(out.good(),"output");
    }
    llama_backend_free();
}
