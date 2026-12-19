// SPDX-License-Identifier: MIT
#include "llama.h"
#include <fstream>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto vocab = llama_model_get_vocab(model);
    if (llama_vocab_n_tokens(vocab) != 200058) return 4;
    std::ifstream corpus(argv[2], std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(corpus)), {});
    std::vector<llama_token> ids(text.size()+16);
    if (llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,false)<128)
        return 5;
    if (!std::ofstream(std::string(argv[3])+".i32",std::ios::binary).write((char*)ids.data(),128*4)) return 6;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 7;
    std::ofstream out(std::string(argv[3])+".bin",std::ios::binary);
    using Clock = std::chrono::steady_clock;
    constexpr int vocab_size=200058, steps=8;
    std::vector<float> logits((steps+1)*vocab_size);
    for(int rep=0;rep<3;rep++){
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_token next=0;
        double pre=0,decode=0;
        for(int i=0;i<=steps;i++){
            const auto start=Clock::now();
            if(llama_decode(ctx,llama_batch_get_one(i?&next:ids.data(),i?1:128)))return 8;
            auto z=llama_get_logits_ith(ctx,-1);
            if(!z)return 9;
            const double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if(i)decode+=elapsed;
            else pre=elapsed;
            if(!std::all_of(z,z+vocab_size,[](float x){return std::isfinite(x);}))return 10;
            auto dst=logits.data()+i*vocab_size;
            if(!rep)std::copy_n(z,vocab_size,dst);
            else if(std::memcmp(dst,z,vocab_size*sizeof(float)))return 11;
            next=std::max_element(z,z+vocab_size)-z;
        }
        std::cout<<"llama "<<argv[3]<<" "<<rep<<" "<<pre<<" "<<decode<<std::endl;
    }
    out.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
    out.close();
    if(!out)return 10;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
