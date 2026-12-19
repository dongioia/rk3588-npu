// SPDX-License-Identifier: AGPL-3.0-only
#include <bits/stdc++.h>
#include <dlfcn.h>
#include <sched.h>
#include <vulkan/vulkan.h>
#include "llama.h"
#include "ggml-cpu.h"
#include "gguf.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "triad_spv.h"
using namespace std;
using Clock = chrono::steady_clock;
double ms(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }
void require(bool ok, const char *msg) {
    if (!ok) {
        cerr << msg << endl;
        abort();
    }
}
#include "queue.inc"
extern "C" {
void *g1w8_rocket_i8_ctx_create(int);
void g1w8_rocket_i8_ctx_free(void *);
void *g1w8_rocket_i8_weights_pack_gw(void *, int, int, int, const int8_t *, int);
void g1w8_rocket_i8_weights_free(void *, void *);
int g1w8_planes(int, void *, const int8_t *, int32_t *, void *);
void g1w8_ledger(uint64_t *);
}
#include "middle.inc"
using Token = llama_token;
const string questions[] = {"show the current date", "show disk space in human readable format",
                            "mostra i 5 processi che consumano più memoria",
                            "show the running kernel version", "conta le righe del file note.txt"};
struct Frame {
    Token id;
    float logits[V];
};
int main(int argc, char **argv) {
    require(argc == 5, "lx model prompt mode oracle");
    cpu_set_t mask;
    require(!sched_getaffinity(0, sizeof(mask), &mask), "mask");
    for (int i = 0; i < CPU_SETSIZE; i++)
        if (CPU_ISSET(i, &mask))
            require(i >= 4 && i <= 7, "A76 only");
    string mode = argv[3], system;
    ifstream prompt(argv[2]);
    getline(prompt, system);
    require(system.size() > 200, "system");
    bool write = mode == "write", live = mode == "rocket" || mode == "ask",
         ask = mode == "ask" || mode == "ask-cpu";
    require(write || live || ask || mode == "host" || mode == "cpu", "mode");
    auto set = (void (*)(decltype(&hook)))dlsym(RTLD_DEFAULT, "lx_set");
    require((write || mode == "cpu" || mode == "ask-cpu") ? !set : !!set, "backend");
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto model = llama_model_load_from_file(argv[1], mp);
    require(model, "model");
    auto vocab = llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab) == V, "vocab");
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;

    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx = llama_init_from_model(model, cp);
    require(ctx, "ctx");
    unique_ptr<Head> head;
    if (set)
        head = make_unique<Head>(argv[1], live);
    if (set) {
        auto bind_rows = (void (*)(const void *, int))dlsym(RTLD_DEFAULT, "lx_bind_rows");
        require(bind_rows, "activation binding");
        bind_rows(head->x, !live);
    }
    vector<Token> cache;
    vector<Frame> frames(160);
    auto request = [&](string question, FILE *oracle, int index, char backend) {
        auto start = Clock::now();
        string p = "<|im_start|>system\n" + system +
                   "<|im_end|>\n<|im_start|>user\nQuestion: " + question +
                   "<|im_end|>\n<|im_start|>assistant\n";
        vector<Token> ids(2048);
        int n = llama_tokenize(vocab, p.data(), p.size(), ids.data(), 2048, true, true);
        require(n > 0 && n <= 1888, "prompt length");
        ids.resize(n);
        int common = 0;
        while (common < (ask ? n - 1 : n - 64) && common < int(cache.size()) &&
               cache[common] == ids[common])
            common++;
        if (!ask)
            require(n - common == 64, "prefill width");
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, common, -1), "prefix");
        require(!llama_decode(ctx, llama_batch_get_one(ids.data() + common, n - common)),
                "prefill");
        double prefill = ms(start);
        cache = ids;
        auto sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(V, 64, 1.1f, 0, 0));
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        string answer;
        int count = 0;
        double first = 0;
        for (; count < 160;) {
            auto &f = frames[count++];
            if (oracle)
                memcpy(f.logits, llama_get_logits_ith(ctx, -1), sizeof f.logits);
            f.id = llama_sampler_sample(sampler, ctx, -1);
            if (count == 1)
                first = ms(start);
            if (llama_vocab_is_eog(vocab, f.id))
                break;
            char buf[1024];
            int len = llama_token_to_piece(vocab, f.id, buf, sizeof buf, 0, false);
            require(len >= 0, "piece");
            answer.append(buf, len);
            cache.push_back(f.id);
            require(!llama_decode(ctx, llama_batch_get_one(&f.id, 1)), "decode");
        }
        double elapsed = ms(start);
        llama_sampler_free(sampler);
        require(llama_vocab_is_eog(vocab, frames[count - 1].id), "no EOG");
        if (ask) {
            for (unsigned char c : answer)
                if (c < 32 && c != 10 && c != 9)
                    require(false, "terminal control byte");
            cout << answer << endl;
            return;
        }
        if (oracle)
            for (int j = 0; j < count; j++) {
                auto &f = frames[j];
                for (float a : f.logits)
                    require(isfinite(a), "nonfinite");
                if (write)
                    require(fwrite(&f, sizeof f, 1, oracle) == 1, "write");
                else {
                    Frame ref;
                    require(fread(&ref, sizeof ref, 1, oracle) == 1, "read");
                    if (memcmp(&f, &ref, sizeof f)) {
                        for (int i = 0; i < V; i++)
                            if (memcmp(f.logits + i, ref.logits + i, 4)) {
                                cerr << "mismatch " << index << " " << j << " " << i << " "
                                     << hexfloat << f.logits[i] << " " << ref.logits[i] << endl;
                                break;
                            }
                        require(false, "oracle mismatch");
                    }
                }
            }
        if (index >= 0) {
            cout << backend << " " << index << " " << count << " " << prefill << " " << first << " "
                 << elapsed;
            if (write) {
                replace(answer.begin(), answer.end(), '\n', ' ');
                cout << " " << answer;
            }
            cout << endl;
        }
    };

    if (ask) {
        active = head.get();
        if (set) {
            active->reset(32, true);
            set(nullptr);
        }
        string line;
        while (getline(cin, line))
            if (!line.empty())
                request(line, nullptr, -1, 'H');
    } else {
        auto file = fopen(argv[4], write ? "wb" : "rb");
        require(file, "oracle");
        const string choices = "CPMNDRGYB";
        string selected = "PPP";
        map<char, vector<double>> train[3];
        long second = 0;
        for (int pass = 0; pass < 2; pass++) {
            const string &question = questions[pass ? 3 : 0];
            llama_memory_clear(llama_get_memory(ctx), true);
            if (set)
                set(nullptr);
            string p = "<|im_start|>system\n" + system +
                       "<|im_end|>\n<|im_start|>user\nQuestion: " + question +
                       "<|im_end|>\n<|im_start|>assistant\n";
            cache.resize(2048);
            int n = llama_tokenize(vocab, p.data(), p.size(), cache.data(), 2048, true, true);
            require(n > 64 && n < 512, "prompt");
            cache.resize(n - 64);
            require(!llama_decode(ctx, llama_batch_get_one(cache.data(), cache.size())),
                    "warm prefix");
            if (!pass && set) {
                active = head.get();
                set(capture);
                request(question, file, -1, 'Z');
                rewind(file);
                set(nullptr);
                active->bench();
                active = nullptr;
            }
            if (pass == 1)
                second = ftell(file);
            string order = write ? "C" : choices;
            if (live) {
                string rev(choices.rbegin(), choices.rend());
                order = pass ? "H" + rev + choices + "H" : choices + rev;
            }
            for (char code : order) {
                active = code == 'C' ? nullptr : head.get();
                if (active) {
                    active->route = code == 'H' ? selected : string(3, code);
                    active->reset(32, true);
                }
                if (set)
                    set(active ? hook : nullptr);
                if (!write)
                    require(!fseek(file, second, SEEK_SET), "seek");
                request(question, file, pass, code);
                if (active) {
                    active->report();
                    if (live && !pass)
                        for (int b = 0; b < 3; b++)
                            train[b][code].push_back(active->layers[b].rec.elapsed);
                }
                cout << "verified " << code << " " << (ftell(file) - second) / sizeof(Frame)
                     << endl;
            }
            if (live && !pass) {
                for (int b = 0; b < 3; b++) {
                    auto &cost = train[b];
                    const auto &cpu = cost.at('P');
                    double best = cpu.at(0) + cpu.at(1);
                    for (auto &[key, v] : cost) {
                        require(v.size() == 2, "training pairs");
                        if (v[0] < cpu[0] && v[1] < cpu[1] && v[0] + v[1] < best) {
                            selected[b] = key;
                            best = v[0] + v[1];
                        }
                    }
                }
                cout << "selected " << selected << endl;
            }
        }
        require(write || fgetc(file) == EOF, "oracle length");
        require(!fclose(file), "close");
    }
    if (set)
        set(nullptr);
    head.reset();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    uint64_t counts[2]{};
    g1w8_ledger(counts);
    if (!ask)
        cout << "ledger " << counts[0] << " " << counts[1] << endl;
}
