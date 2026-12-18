// SPDX-License-Identifier: MIT
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
static std::string label;
static bool capture(ggml_tensor *t, bool ask, void *) {
    std::string n(t->name);
    if (ask)
        return n.rfind("l_out-", 0) == 0 || n == "attn_out-0" || n == "ffn_out-0" ||
               n == "Qcur-0" || n == "Kcur-0" || n == "Vcur-0" || n == "ffn_moe_topk-0";
    if (n.find('/') != std::string::npos || !ggml_is_contiguous(t))
        return true;
    std::ofstream out(label + n, std::ios::binary);
    out.write((char *)t->data, ggml_nbytes(t));
    return out.good();
}
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 200058)
        return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.cb_eval = capture;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 4;
    llama_token ids[256];
    if (!std::ifstream(argv[2], std::ios::binary).read((char *)ids, sizeof(ids)))
        return 5;
    for (int count : {8, 128}) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i = 0; i < 3; i++) {
            label = std::to_string(count) + "_" + std::to_string(i) + "_";
            auto batch = llama_batch_get_one(ids + (i ? count + i - 1 : 0), i ? 1 : count);
            if (llama_decode(ctx, batch))
                return 6;
            float *z = llama_get_logits_ith(ctx, -1);
            if (!z || !std::all_of(z, z + 200058, [](float x) { return std::isfinite(x); }))
                return 7;
            if (!std::ofstream(label + "logits", std::ios::binary)
                     .write((char *)z, 200058 * sizeof(float)))
                return 8;
            std::cout << label << " " << std::max_element(z, z + 200058) - z << std::endl;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
