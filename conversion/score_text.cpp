// SPDX-License-Identifier: MIT
// CPU-only quality probe. Logits are reduced immediately, never written to disk.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char **argv) try {
    check(argc == 4, "usage: score_text MODEL CORPUS WINDOWS");
    constexpr int width = 512, batch_size = 128;
    int count = std::stoi(argv[3]);
    check(count > 0 && count <= 32, "invalid window count");
    std::ifstream in(argv[2], std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), {});
    check(!text.empty() && text.size() < 16000000, "invalid corpus");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    check(model, "model load failed");
    auto vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> ids(text.size() + 16);
    int nt = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, false);
    check(nt >= count * width, "short input");
    auto cp = llama_context_default_params();
    cp.n_ctx = width;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_threads = cp.n_threads_batch = 4;
    auto ctx = llama_init_from_model(model, cp);
    check(ctx, "context failed");
    auto batch = llama_batch_init(batch_size, 0, 1);
    auto run = [&](const llama_token *tokens, int offset, int rows, bool all) {
        batch.n_tokens = rows;
        for (int i = 0; i < rows; ++i) {
            batch.token[i] = tokens[i];
            batch.pos[i] = offset + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = all || i == rows - 1;
        }
        check(llama_decode(ctx, batch) == 0, "decode failed");
    };
    std::cout << std::setprecision(17);
    for (int w = 0; w < count; ++w) {
        llama_memory_clear(llama_get_memory(ctx), true);
        auto p = ids.data() + w * width;
        double loss = 0;
        int hits = 0;
        for (int start = 0; start < width - 1; start += batch_size) {
            int rows = std::min(batch_size, width - 1 - start);
            run(p + start, start, rows, start >= 256);
            if (start < 256) continue;
            for (int i = 0; i < rows; ++i) {
                auto logits = llama_get_logits_ith(ctx, i);
                check(logits, "missing logits");
                auto best = std::max_element(logits, logits + nv);
                int target = p[start+i+1];
                check(target >= 0 && target < nv, "invalid target");
                hits += (best - logits == target);
                double sum = 0;
                for (int j = 0; j < nv; ++j) sum += std::exp(logits[j] - *best);
                loss += std::log(sum) - (logits[target] - *best);
            }
        }
        check(std::isfinite(loss) && loss >= 0, "invalid loss");
        std::cout << "window " << w << " " << loss << " " << hits << std::endl;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    run(ids.data(), 0, 128, false);
    std::cout << "greedy";
    for (int i = 0; i < 16; ++i) {
        auto logits = llama_get_logits_ith(ctx, -1);
        check(logits, "missing greedy logits");
        llama_token token = std::max_element(logits, logits + nv) - logits;
        std::cout << " " << token;
        if (llama_vocab_is_eog(vocab, token) || i == 15) break;
        run(&token, 128 + i, 1, false);
    }
    std::cout << std::endl;
    std::ofstream out("input.i32", std::ios::binary);
    out.write(reinterpret_cast<const char*>(ids.data()), count * width * sizeof(llama_token));
    check(out.good(), "input export failed");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
