// SPDX-License-Identifier: MIT
#include "llama.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 3) return 2;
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
    if (llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,false)<2048)
        return 5;
    if (!std::ofstream("long.i32",std::ios::binary).write((char*)ids.data(),2048*4)) return 6;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 7;
    for(int pos=0;pos<2048;) {
        int n=pos==1024 ? 1 : 128-pos%128;
        if(llama_decode(ctx,llama_batch_get_one(ids.data()+pos,n))) return 8;
        pos+=n;
        auto z=llama_get_logits_ith(ctx,-1);
        if (!z || !std::ofstream(std::to_string(pos)+".f32",std::ios::binary).write((char*)z,200058*4)) return 9;
        std::cout << pos << std::endl;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
