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
int g1w8_planes(void *, const int8_t *, int32_t *, void *);
void g1w8_ledger(uint64_t *);
}
#ifdef LX_MIDDLE
#include "middle/middle.inc"
#else
constexpr int V = 151936, H = 1536, N = 384, G = 8192, B = 6;
int unpack(const block_q6_K &w, int k) {
    int l = w.ql[k / 128 * 64 + k % 64] >> (k % 128 / 64 * 4);
    int h = w.qh[k / 128 * 32 + k % 32] >> (k % 128 / 32 * 2);
    return ((l & 15) | ((h & 3) << 4)) - 32;
}
struct Head {
    vector<block_q6_K> tail;
    unique_ptr<IntegerQueue> gpu;
    void *ctx = nullptr, *pack = nullptr;
    int calls = 0;
    bool rocket = false;
    int32_t raw[96 * 4 * N]{};
    int8_t padded[4 * 3072]{};
    block_q8_K x[B];
    float scale[B][G];
    future<int> pending;
    Head(const char *file, bool device) : tail((G + N) * B), rocket(device) {
        ggml_context *meta = nullptr;
        auto gg = gguf_init_from_file(file, {true, &meta});
        require(gg, "gguf");
        int i = gguf_find_tensor(gg, "token_embd.weight");
        auto t = ggml_get_tensor(meta, "token_embd.weight");
        require(i >= 0 && t && t->type == GGML_TYPE_Q6_K && t->ne[0] == H && t->ne[1] == V &&
                    gguf_find_tensor(gg, "output.weight") < 0,
                "tied Q6_K");
        ifstream in(file, ios::binary);
        in.seekg(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, i) +
                 (V - G - N) * B * sizeof(block_q6_K));
        require(bool(in.read((char *)tail.data(), tail.size() * sizeof(block_q6_K))), "tail");
        gguf_free(gg);
        ggml_free(meta);
        gpu = make_unique<IntegerQueue>(1, G, B);
        auto w = (uint32_t *)gpu->ptr[1];
        vector<int8_t> matrix(N * 3072);
        for (int j = 0; j < G + N; j++)
            for (int b = 0; b < B; b++) {
                auto &q = tail[j * B + b];
                if (j < G) {
                    scale[b][j] = ggml_fp16_to_fp32(q.d);
                    for (int i = 0; i < 64; i++) {
                        uint32_t v = 0;
                        for (int k = 0; k < 4; k++)
                            v |= uint32_t(uint8_t(unpack(q, 4 * i + k))) << (8 * k);
                        w[(68 * b + i) * G + j] = v;
                    }
                    for (int i = 0; i < 4; i++)
                        memcpy(w + (68 * b + 64 + i) * G + j, q.scales + 4 * i, 4);
                } else
                    for (int k = 0; k < 256; k++)
                        matrix[(j - G) * 3072 + b * 512 + k / 16 * 32 + k % 16] = unpack(q, k);
            }
        if (rocket) {
            ctx = g1w8_rocket_i8_ctx_create(3);
            require(ctx, "ctx");
            pack = g1w8_rocket_i8_weights_pack_gw(ctx, 4, 3072, N, matrix.data(), 32);
            require(pack, "pack");
        }
    }
    ~Head() {
        if (pack)
            g1w8_rocket_i8_weights_free(ctx, pack);
        if (ctx)
            g1w8_rocket_i8_ctx_free(ctx);
    }
    void start(ggml_tensor *t) {
        require(t->type == GGML_TYPE_F32 && t->src[0]->type == GGML_TYPE_Q6_K &&
                    t->src[1]->type == GGML_TYPE_F32 && ggml_nelements(t->src[1]) == H &&
                    ggml_is_contiguous(t->src[1]) && ggml_is_contiguous(t),
                "head shape");
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float((float *)t->src[1]->data, x, H);
        for (int b = 0; b < B; b++) {
            memcpy((char *)gpu->ptr[0] + 256 * b, x[b].qs, 256);
            for (int k = 0; k < 16; k++)
                memcpy(padded + 512 * b + 32 * k, x[b].qs + 16 * k, 16);
        }
        gpu->submit_work();
        if (rocket)
            pending = async(launch::async, [this] { return g1w8_planes(ctx, padded, raw, pack); });
        calls++;
    }
    void finish(float *out) {
        gpu->finish_work();
        if (rocket)
            require(!pending.get(), "rocket");
        float *dst = out + V - G - N;
        fill(dst, dst + G, 0.f);
        for (int b = 0; b < B; b++) {
            const int *src = (int *)gpu->ptr[2] + b * G;
            for (int j = 0; j < G; j++)
                dst[j] += float(src[j]) * (scale[b][j] * x[b].d);
        }
        for (int j = G; j < G + N; j++) {
            float v = 0;
            for (int b = 0; b < B; b++) {
                auto &q = tail[j * B + b];
                int dot = 0;
                for (int g = 0; g < 16; g++) {
                    int d = 0;
                    if (rocket)
                        d = raw[(b * 16 + g) * 4 * N + j - G];
                    else
                        for (int k = g * 16; k < g * 16 + 16; k++)
                            d += unpack(q, k) * x[b].qs[k];
                    dot += d * q.scales[g];
                }
                v += float(dot) * (ggml_fp16_to_fp32(q.d) * x[b].d);
            }
            out[V - G - N + j] = v;
        }
    }
};
Head *active = nullptr;
int hook(ggml_tensor *t, int ith, int finish) {
    if (!ith) {
        if (finish)
            active->finish((float *)t->data);
        else
            active->start(t);
    }
    return G + N;
}
#endif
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
#ifdef LX_WIDE
    if (!ask) {
        cp.n_seq_max = 4;
        cp.kv_unified = true;
    }
#endif
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx = llama_init_from_model(model, cp);
    require(ctx, "ctx");
    unique_ptr<Head> head;
    if (set)
        head = make_unique<Head>(argv[1], live);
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
        while (common < n - 1 && common < int(cache.size()) && cache[common] == ids[common])
            common++;
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, common, -1), "prefix");
        require(!llama_decode(ctx, llama_batch_get_one(ids.data() + common, n - common)),
                "prefill");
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
            cout << backend << " " << index << " " << count << " " << first << " " << elapsed;
            if (write) {
                replace(answer.begin(), answer.end(), '\n', ' ');
                cout << " " << answer;
            }
            cout << endl;
        }
    };
#ifdef LX_WIDE
#include "middle/batch.inc"
#endif
    if (ask) {
        active = head.get();
        if (set)
            set(hook);
        string line;
        while (getline(cin, line))
            if (!line.empty())
                request(line, nullptr, -1, 'H');
    } else {
        string runs = write ? "C" : mode == "cpu" ? "C" : live ? "CHHC" : "CH";
        for (char backend : runs) {
            active = backend == 'H' ? head.get() : nullptr;
            if (set)
                set(active ? hook : nullptr);
            llama_memory_clear(llama_get_memory(ctx), true);
            cache.clear();
            auto file = fopen(argv[4], write ? "wb" : "rb");
#ifdef LX_MIDDLE
            require(file, "oracle");

            request("print the hostname", file, -1, backend);
            if (active) {
                require(active->calls == 3, "warm tiles");
                active->reset();
            }
#else
            require(file, "oracle");
            int before = head ? head->calls : 0;
            request("print the hostname", file, -1, backend);
#endif
            for (int i = 0; i < int(size(questions)); i++)
                request(questions[i], file, i, backend);
#ifdef LX_MIDDLE
            if (active) {
                require(active->calls == 15, "dispatch count");
                active->report();
                active->reset();
            }
#ifdef LX_WIDE
            group(file, backend);
            if (active) {
                active->report();
                active->reset();
            }
#endif
#endif
            long total = ftell(file) / sizeof(Frame);
            require(write || fgetc(file) == EOF, "oracle length");
            require(!fclose(file), "close");
#ifndef LX_MIDDLE
            if (active)
                require(active->calls - before == total, "dispatch count");
#endif
            cout << "verified " << backend << " " << total << endl;
        }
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
