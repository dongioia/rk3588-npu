// SPDX-License-Identifier: MIT
// Resident lxask on four Cortex-A76 cores. One question per input line, one answer per question.
//   ask MODEL PROMPT EXAMPLES                       answer questions from standard input
//   ask MODEL PROMPT EXAMPLES --check QUESTIONS     compare every answer with one-token-at-a-time decoding
//
// Commands are predictable, and a pass over four rows costs about 1.6 times a pass over one. So a small table of
// example commands guesses the next 3 or 7 tokens, the model checks them in one pass, and the first wrong guess ends
// the run. The model still picks every token, so guesses change the time and not the answer.
#include "llama.h"
#include <arm_neon.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
using Token = llama_token;
using Tokens = std::vector<Token>;

constexpr int ORDER = 5;            // longest context of the table
constexpr int DRAFTS = 7;           // most guesses in one pass
constexpr int ROWS = 56;            // most rows in one pass after the system prompt, see flash_attn_type
constexpr int LIMIT = 160;          // longest answer
constexpr int WINDOW = 64;          // recent tokens under the repetition penalty
constexpr float PENALTY = 1.1f;
constexpr float COST[DRAFTS + 1] = {54, 0, 0, 85, 0, 0, 0, 156};  // ms per pass with 0, 3 and 7 guesses, ROCK 5B+

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void need(bool ok, const char *what) { if (!ok) { fprintf(stderr, "ask: %s\n", what); _Exit(1); } }
static std::string slurp(const char *path) {
    std::ifstream f(path, std::ios::binary); need(bool(f), path);
    return {std::istreambuf_iterator<char>(f), {}};
}
static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> r; size_t a = 0;
    for (size_t b; (b = s.find(sep, a)) != s.npos; a = b + 1) r.push_back(s.substr(a, b - a));
    if (a < s.size()) r.push_back(s.substr(a));
    return r;
}

// Weighted counts of the token that follows each run of 1 to ORDER tokens.
struct Table {
    std::unordered_map<uint64_t, std::vector<std::pair<Token, float>>> next;
    static uint64_t key(const Token *end, int k) {
        uint64_t h = k;
        for (int i = k; i; i--) { h = (h ^ uint32_t(end[-i])) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
        return h;
    }
    void add(const Tokens &s, float w) {
        for (size_t i = 1; i < s.size(); i++) for (int k = 1; k <= ORDER && size_t(k) <= i; k++) {
            auto &v = next[key(s.data() + i, k)];
            auto it = std::find_if(v.begin(), v.end(), [&](auto &p) { return p.first == s[i]; });
            if (it != v.end()) it->second += w; else v.push_back({s[i], w});
        }
    }
};

// Most likely next token and its probability: contexts mixed from the longest down, each by how much it was seen.
struct Predictor {
    std::vector<float> p, c; Tokens seen, here;
    explicit Predictor(int n) : p(n), c(n) {}
    std::pair<Token, float> operator()(const Tokens &h, const Table &near, const Table &all) {
        float left = 1;
        for (int k = std::min<int>(ORDER, h.size()); k && left >= .02f; k--) {
            const uint64_t key = Table::key(h.data() + h.size(), k); float sum = 0;
            auto take = [&](const Table &t, float w) {
                auto it = t.next.find(key); if (it == t.next.end()) return;
                for (auto &x : it->second) { if (!c[x.first]) here.push_back(x.first); c[x.first] += w * x.second; sum += w * x.second; }
            };
            take(all, 1); take(near, 2);
            if (here.empty()) continue;
            const float trust = sum / (sum + 2 * here.size());
            for (Token t : here) { if (!p[t]) seen.push_back(t); p[t] += left * trust * c[t] / sum; c[t] = 0; }
            here.clear(); left *= 1 - trust;
        }
        std::pair<Token, float> best{-1, 0};
        for (Token t : seen) { if (p[t] > best.second) best = {t, p[t]}; p[t] = 0; }
        seen.clear(); return best;
    }
};

static std::vector<std::string> words(const std::string &s) {
    std::vector<std::string> r; std::string w;
    for (char c : s + " ") if (isalnum((unsigned char)c) || strchr("._-", c)) w += char(tolower(c)); else if (!w.empty()) { r.push_back(w); w.clear(); }
    std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); return r;
}

struct Ask {
    llama_model *model; const llama_vocab *vocab; llama_context *ctx; llama_batch batch; int vocab_size;
    Tokens head, tail, kept; Predictor predict{0};
    std::vector<Tokens> commands; std::unordered_map<std::string, std::vector<int>> index; Table all;
    std::atomic<bool> ready{false}; std::thread builder;
    long passes = 0, guessed = 0, right = 0;

    Tokens tokens(const std::string &s, bool special = true) const {
        Tokens v(s.size() + 8); int n = llama_tokenize(vocab, s.data(), s.size(), v.data(), v.size(), false, special);
        need(n >= 0, "tokens"); v.resize(n); return v;
    }
    Ask(const char *path, const char *prompt, const char *examples) {
        llama_log_set([](ggml_log_level l, const char *t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
        llama_backend_init();
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
        model = llama_model_load_from_file(path, mp); need(model, "model");
        vocab = llama_model_get_vocab(model); vocab_size = llama_vocab_n_tokens(vocab); predict = Predictor(vocab_size);
        auto cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4;
        // Below 64 rows this path computes every row alone, so a score does not depend on the rest of the pass.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, cp); need(ctx, "context"); batch = llama_batch_init(512, 0, 1);
        head = tokens("<|im_start|>system\n" + split(slurp(prompt), '\n').at(0) + "<|im_end|>\n<|im_start|>user\nQuestion:");
        tail = tokens("<|im_end|>\n<|im_start|>assistant\n"); run(kept = head, 0, 0);
        // The table is built on the small cores. Questions that arrive earlier are answered without guesses.
        builder = std::thread([this, text = slurp(examples)] {
            cpu_set_t small; CPU_ZERO(&small); for (int i = 0; i < 4; i++) CPU_SET(i, &small);
            sched_setaffinity(0, sizeof small, &small);
            for (auto &r : split(text, '\0')) {
                const size_t tab = r.find('\t'); if (tab == r.npos) continue;
                for (auto &w : words(r.substr(0, tab))) index[w].push_back(commands.size());
                commands.push_back(tokens("<|im_start|>assistant\n```bash\n" + r.substr(tab + 1) + "\n```<|im_end|>"));
                all.add(commands.back(), 1);
            }
            ready = true;
        });
    }
    ~Ask() { builder.join(); llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free(); }

    void run(const Tokens &in, int pos, int scored) {
        need(in.size() <= 512, "pass size"); batch.n_tokens = in.size();
        for (size_t i = 0; i < in.size(); i++) {
            batch.token[i] = in[i]; batch.pos[i] = pos + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
            batch.logits[i] = int(in.size() - i) <= scored;
        }
        need(!llama_decode(ctx, batch), "decode");
    }
    // Greedy choice after the repetition penalty, like llama.cpp's penalty and greedy samplers. Each row is used once.
    Token choose(int row, const Tokens &answer) const {
        float *s = llama_get_logits_ith(ctx, row); need(s, "scores");
        Tokens recent(answer.end() - std::min<size_t>(answer.size(), WINDOW), answer.end());
        std::sort(recent.begin(), recent.end()); recent.erase(std::unique(recent.begin(), recent.end()), recent.end());
        for (Token t : recent) s[t] = s[t] <= 0 ? s[t] * PENALTY : s[t] / PENALTY;
        float32x4_t m = vdupq_n_f32(-INFINITY); int i = 0;
        for (; i + 4 <= vocab_size; i += 4) m = vmaxq_f32(m, vld1q_f32(s + i));
        float top = vmaxvq_f32(m);
        for (; i < vocab_size; i++) top = std::max(top, s[i]);
        return std::find(s, s + vocab_size, top) - s;
    }
    // Words of the question and the answers to the most similar example questions.
    Table similar(const std::string &q) const {
        Table t; t.add(tokens(" " + q, false), .2f); t.add(tokens(q, false), .2f);
        std::unordered_map<int, float> score;
        for (auto &w : words(q)) {
            auto it = index.find(w); if (it == index.end()) continue;
            const float rare = std::log(commands.size() / (it->second.size() + 1.0));
            if (rare >= 1.2f) for (int i : it->second) score[i] += rare;
        }
        std::vector<std::pair<float, int>> best; for (auto &x : score) best.push_back({-x.second, x.first});
        const size_t k = std::min<size_t>(12, best.size()); std::partial_sort(best.begin(), best.begin() + k, best.end());
        for (size_t i = 0; i < k; i++) { const float r = best[i].first / best[0].first; t.add(commands[best[i].second], r * r / (1 + .3f * i)); }
        return t;
    }
    // Guesses worth checking next. `rows` prompt tokens share the pass, and four rows cost less than a group cut short.
    Tokens guess(Tokens h, const Table &near, int rows) {
        Tokens g; float sum[DRAFTS + 1] = {1}, chain = 1;
        while (g.size() < DRAFTS) {
            auto [t, p] = predict(h, near, all); if (t < 0) break;
            h.push_back(t); g.push_back(t); chain *= p; sum[g.size()] = sum[g.size() - 1] + chain;
        }
        size_t n = 0;
        if (rows > 1) { n = (4 - rows % 4) % 4; while (n + 4 <= g.size() && sum[n + 4] - sum[n] > 1) n += 4; }
        else for (size_t d : {3, 7}) if (d <= g.size() && sum[d] / COST[d] > sum[n] / COST[n]) n = d;
        g.resize(std::min(n, g.size())); return g;
    }
    Tokens answer(const std::string &question, bool drafts, double *first = nullptr) {
        const double start = now(); drafts = drafts && ready;
        Tokens prompt = head, words = tokens(" " + question, false);
        if (words.size() > 1700) { fprintf(stderr, "ask: question too long\n"); return {}; }
        prompt.insert(prompt.end(), words.begin(), words.end()); prompt.insert(prompt.end(), tail.begin(), tail.end());
        size_t same = 0; while (same + 1 < prompt.size() && same < kept.size() && kept[same] == prompt[same]) same++;
        llama_memory_t mem = llama_get_memory(ctx); need(llama_memory_seq_rm(mem, 0, same, -1), "cache");
        Table near; if (drafts) near = similar(question);
        Tokens out, history = tokens("<|im_start|>assistant\n"), todo(prompt.begin() + same, prompt.end());
        for (; todo.size() > ROWS; same += ROWS) { run(Tokens(todo.begin(), todo.begin() + ROWS), same, 0); todo.erase(todo.begin(), todo.begin() + ROWS); }
        int pos = same; kept = prompt;
        for (bool stop = false; !stop;) {
            Tokens g; if (drafts) g = guess(history, near, todo.size());
            const int rows = todo.size(); todo.insert(todo.end(), g.begin(), g.end());
            run(todo, pos, g.size() + 1); passes++; guessed += g.size(); size_t ok = 0;
            for (;; ok++) {
                const Token t = choose(rows - 1 + ok, out); out.push_back(t); history.push_back(t);
                if (first && out.size() == 1) *first = now() - start;
                stop = llama_vocab_is_eog(vocab, t) || out.size() == LIMIT;
                if (stop || ok == g.size() || g[ok] != t) break;
                kept.push_back(t);
            }
            right += ok; pos += rows + ok;
            if (ok < g.size()) need(llama_memory_seq_rm(mem, 0, pos, -1), "cache");
            if (!stop) { todo = {out.back()}; kept.push_back(out.back()); }
        }
        return out;
    }
    std::string text(const Tokens &t) const {
        std::string s; char piece[1024];
        for (Token x : t) { if (llama_vocab_is_eog(vocab, x)) break; int n = llama_token_to_piece(vocab, x, piece, sizeof piece, 0, false); need(n >= 0, "text"); s.append(piece, n); }
        return s;
    }
};

int main(int argc, char **argv) {
    need(argc == 4 || (argc == 6 && !strcmp(argv[4], "--check")), "usage: ask MODEL PROMPT EXAMPLES [--check QUESTIONS]");
    Ask ask(argv[1], argv[2], argv[3]); std::string line;
    if (argc == 4) {
        while (std::getline(std::cin, line)) if (!line.empty()) {
            const std::string s = ask.text(ask.answer(line, true));
            const bool plain = std::all_of(s.begin(), s.end(), [](unsigned char c) { return (c >= 32 && c != 127) || c == '\n' || c == '\t'; });
            if (!plain) fprintf(stderr, "ask: control character in the answer\n");
            std::cout << (plain ? s : "") << std::endl;
        }
        return 0;
    }
    while (!ask.ready) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto questions = split(slurp(argv[5]), '\n'); ask.answer("print the hostname", false);
    double total[2] = {}, first[2] = {}; long n = 0; int same = 0;
    for (size_t q = 0; q < questions.size(); q++) {
        Tokens out[2];
        for (int i = 0; i < 2; i++) {
            const int mode = (i + q) % 2;  // alternate the order: neither mode always runs second
            ask.kept.resize(std::min(ask.kept.size(), ask.head.size()));  // each mode reads the question itself
            double f = 0, t = now(); out[mode] = ask.answer(questions[q], mode, &f); total[mode] += now() - t; first[mode] += f;
        }
        n += out[0].size(); same += out[0] == out[1];
        printf("%s\t%s\t", out[0] == out[1] ? "same" : "DIFFERENT", questions[q].c_str());
        for (Token t : out[0]) printf("%d ", t);
        puts(""); fflush(stdout);
    }
    const double k = questions.size();
    for (int m = 0; m < 2; m++) printf("%s: first token %.0f ms, answer %.0f ms, %.2f tokens/s after the first\n", m ? "guesses" : "plain", first[m] / k, total[m] / k, (n - k) / (total[m] - first[m]) * 1e3);
    printf("%d of %zu answers identical, %ld tokens; %ld passes, %ld of %ld guesses right\n", same, questions.size(), n, ask.passes, ask.right, ask.guessed);
    return same != int(questions.size());
}
