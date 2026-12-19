// SPDX-License-Identifier: AGPL-3.0-only
#include <arm_neon.h>
constexpr int V = 151936, H = 1536, F = 8960, N = 4608, G = F - N, B = 6;
extern "C" uint64_t lx_hits[3], lx_misses[3];
extern "C" double lx_phase[3][6];
static size_t packed_index(int j, int k) {
    return (((j / 1536) * 48 + k / 32) * 1536 + j % 1536) * 32 + k % 32;
}
struct Layer {
    vector<float> input, expected;
    string name, gate;
    unique_ptr<IntegerQueue> gpu;
    void *pack = nullptr, *wide = nullptr;
    vector<int8_t> odd;
    vector<int8_t> matrix;
    struct Scale {
        float d[4], m[4];
        int sc[8][4], mn[8][4];
    };
    vector<Scale> scales;
    void init(int id, gguf_context *gg, ggml_context *meta, ifstream &file, void *ctx) {
        name = "blk." + to_string(id) + ".ffn_up.weight";
        gate = "blk." + to_string(id) + ".ffn_gate.weight";
        int idx = gguf_find_tensor(gg, name.c_str());
        auto t = ggml_get_tensor(meta, name.c_str());
        require(idx >= 0 && t && t->type == GGML_TYPE_Q4_K && t->ne[0] == H && t->ne[1] == F,
                "Q4_K projection");
        file.seekg(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx));
        gpu = make_unique<IntegerQueue>(64, G, 48);
        matrix.resize(N * H);
        vector<int8_t> linear(N * H);
        odd.resize(N * H / 2);
        scales.resize(F / 4 * B);
        for (int j = 0; j < F; j++)
            for (int b = 0; b < B; b++) {
                block_q4_K q;
                require(bool(file.read((char *)&q, sizeof q)), "block");
                auto &s = scales[j / 4 * B + b];
                ggml_fp16_t half[2];
                memcpy(half, &q, sizeof half);
                s.d[j % 4] = ggml_fp16_to_fp32(half[0]);
                s.m[j % 4] = ggml_fp16_to_fp32(half[1]);
                for (int g = 0; g < 8; g++) {
                    auto a = q.scales;
                    s.sc[g][j % 4] = g < 4 ? a[g] & 63 : (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4);
                    s.mn[g][j % 4] = g < 4 ? a[g + 4] & 63 : (a[g + 4] >> 4) | ((a[g] >> 6) << 4);
                    for (int k = 0; k < 32; k++) {
                        int u = b * 256 + g * 32 + k;
                        int v = (q.qs[g / 2 * 32 + k] >> (4 * (g % 2))) & 15;
                        if (j < N) {
                            matrix[packed_index(j, u)] = linear[j * H + u] = v;
                            if (g % 2)
                                odd[((j / 4 * 24 + u / 64) * 8 + k / 4) * 16 + j % 4 * 4 + k % 4] =
                                    v;
                        } else
                            ((int8_t *)gpu->ptr[1])[(u / 4 * G + j - N) * 4 + u % 4] = v;
                    }
                }
            }
        int equal = 0, quartets = 0;
        for (int j = 0; j < N / 4; j++)
            for (int b = 0; b < B; b++)
                for (int g = 0; g < 8; g += 2) {
                    const auto &s = scales[j * B + b];
                    int same = 0;
                    for (int lane = 0; lane < 4; lane++)
                        same += s.sc[g][lane] == s.sc[g + 1][lane];
                    equal += same;
                    quartets += same == 4;
                }
        cout << "scales " << id << " " << equal << " " << quartets << endl;
        int *w = (int *)gpu->ptr[1];
        for (int j = 0; j < G; j++)
            for (int b = 0; b < B; b++) {
                const auto &s = scales[(N + j) / 4 * B + b];
                memcpy(w + (408 + b) * G + j, s.d + j % 4, 4);
                memcpy(w + (414 + b) * G + j, s.m + j % 4, 4);
                for (int g = 0; g < 8; g++) {
                    int k = b * 8 + g;
                    ((uint8_t *)w)[((384 + k / 4) * G + j) * 4 + k % 4] = s.sc[g][j % 4];
                    ((uint8_t *)w)[((396 + k / 4) * G + j) * 4 + k % 4] = s.mn[g][j % 4];
                }
            }
        if (ctx) {
            pack = g1w8_rocket_i8_weights_pack_gw(ctx, 4, H, N, matrix.data(), 32);
            wide = g1w8_rocket_i8_weights_pack_gw(ctx, 32, H, N, linear.data(), 64);
            require(pack && wide, "both packs");
            matrix.clear();
            matrix.shrink_to_fit();
        }
    }
};
struct Head {
    void *ctx = nullptr;
    Layer layers[3];
    int rows = 4, calls = 0;
    bool early = true;
    block_q8_K x[64][B];
    int8_t a[64 * H];
    float result[64 * N];
    int32_t marker = 0;
    future<int> pending;
    Layer *running = nullptr;
    const ggml_tensor *source = nullptr;
    Clock::time_point sent, merging;
    double prep = 0, device = 0, wait = 0, merge = 0, lead = 0;
    double worker[3]{};
    Head(const char *file, bool rocket) {
        if (rocket) {
            require(!getenv("ROCKET_INT8_FP32_OUT") && !getenv("ROCKET_INT8_DEQ"), "raw only");
            require(!setenv("ROCKET_MM_NT", "1536", 1), "width");
            ctx = g1w8_rocket_i8_ctx_create(3);
            require(ctx, "ctx");
        }
        ggml_context *meta = nullptr;
        auto gg = gguf_init_from_file(file, {true, &meta});
        require(gg, "gguf");
        ifstream input(file, ios::binary);
        for (int i = 0; i < 3; i++)
            layers[i].init(i * 13, gg, meta, input, ctx);
        gguf_free(gg);
        ggml_free(meta);
    }
    ~Head() {
        if (ctx) {
            for (auto &l : layers) {
                g1w8_rocket_i8_weights_free(ctx, l.pack);
                g1w8_rocket_i8_weights_free(ctx, l.wide);
            }
            g1w8_rocket_i8_ctx_free(ctx);
        }
    }
    void reset(int n, bool ahead) {
        require(!running && n >= 4 && n <= 64 && !(n & (n - 1)), "mode");
        gpu_ms = window = skew = 0;
        rows = n;
        early = ahead;
        calls = 0;
        prep = device = wait = merge = lead = 0;
        memset(worker, 0, sizeof worker);
        memset(lx_phase, 0, sizeof lx_phase);
        memset(lx_hits, 0, sizeof lx_hits);
        memset(lx_misses, 0, sizeof lx_misses);
    }
    void report() {
        require(!running && calls == 3, "tiles");
        uint64_t hits = 0, misses = 0;
        double submit = 0, fence = 0;
        for (int i = 0; i < 3; i++) {
            hits += lx_hits[i];
            misses += lx_misses[i];
            submit += lx_phase[i][3];
            fence += lx_phase[i][4];
        }
        if (ctx)
            require(hits + misses == (mode != 'S' ? 216 : 432), "commands");
        if (ctx)
            require(window > 0 && gpu_ms > 0 && skew >= 0, "timers");
        cout << "timing " << schedule << " " << gpu_ms << " " << window << " " << skew << endl;
        cout << "profile " << rows << " " << early << " " << calls << " " << prep << " " << device
             << " " << lead << " " << wait << " " << merge << " "
             << (worker[0] + worker[1] + worker[2]) / 3 << " " << submit / 3 << " " << fence / 3
             << " " << hits << " " << misses << endl;
    }
    char mode = 'S';
    int schedule = 0;
    atomic<int> ready{0};
    double gpu_ms = 0, window = 0, skew = 0;
    Clock::time_point dispatch, completed[3];
    // Load each set of four output channels once for all four input rows.
    void odd_four(int j, int pair, int row, int32x4_t *d) {
        auto w = running->odd.data() + (j / 4 * 24 + pair) * 128;
        auto src = a + row * H + pair * 64 + 32;
        for (int k = 0; k < 2; k++) {
            auto w0 = vld1q_s8(w + 64 * k), w1 = vld1q_s8(w + 64 * k + 16);
            auto w2 = vld1q_s8(w + 64 * k + 32), w3 = vld1q_s8(w + 64 * k + 48);
            for (int r = 0; r < 4; r++) {
                auto q = vld1q_s8(src + r * H + 16 * k);
                auto v = vdotq_laneq_s32(d[r], w0, q, 0);
                v = vdotq_laneq_s32(v, w1, q, 1);
                v = vdotq_laneq_s32(v, w2, q, 2);
                d[r] = vdotq_laneq_s32(v, w3, q, 3);
            }
        }
    }
    // Recover the scaled pair from one K64 sum and its odd K32 dot.
    int32x4_t odd_dot(int j, int pair, int row) {
        auto w = running->odd.data() + (j / 4 * 24 + pair) * 128;
        auto src = a + row * H + pair * 64 + 32;
        int32x4_t d{};
        for (int k = 0; k < 8; k++) {
            int32_t word;
            memcpy(&word, src + 4 * k, 4);
            d = vdotq_s32(d, vld1q_s8(w + k * 16), vreinterpretq_s8_s32(vdupq_n_s32(word)));
        }
        return d;
    }
    template <bool stage, bool folded = false, bool fast = false>
    void tiled(int first, int m, const int32_t *ob) {
        alignas(64) int32_t buf[8 * 256];
        int width = 256 / m;
        for (int panel = first; panel < first + 1536; panel += width)
            for (int b = 0; b < B; b++) {
                if constexpr (stage)
                    for (int g = 0; g < 8; g++)
                        memcpy(buf + 256 * g, ob + ((b * 8 + g) * 1536 + panel - first) * m,
                               256 * sizeof(int32_t));
                for (int j = panel; j < panel + width; j += 4)
                    for (int rr = 0; rr < m; rr += 4) {
                        float32x4_t v[4]{};
                        if (b)
                            for (int r = 0; r < 4; r++)
                                v[r] = vld1q_f32(result + (rr + r) * N + j);
                        auto &s = running->scales[j / 4 * B + b];
                        int32x4_t bias[4]{};
                        for (int g = 0; g < 8; g += 2) {
                            auto sl = vld1q_s32(s.sc[g]), sh = vld1q_s32(s.sc[g + 1]);
                            auto ml = vld1q_s32(s.mn[g]), mh = vld1q_s32(s.mn[g + 1]);
                            int u = b * 8 + g;
                            const int32_t *p =
                                stage ? buf + g * 256 + (j - panel) * m + rr * 4
                                      : ob + ((folded ? u / 2 : u) * 1536 + j - first) * m + rr * 4;
                            int32x4_t correction[4]{};
                            if constexpr (fast) {
                                sh = vsubq_s32(sh, sl);
                                odd_four(j, u / 2, rr, correction);
                            }
                            for (int r = 0; r < 4; r++) {
                                auto &q = x[rr + r][b];
                                auto lo = vld1q_s32(p + 4 * r);
                                int32x4_t hi;
                                if constexpr (fast)
                                    hi = correction[r];
                                else if constexpr (folded) {
                                    hi = odd_dot(j, u / 2, rr + r);
                                    lo = vsubq_s32(lo, hi);
                                } else
                                    hi = vld1q_s32(p + (stage ? 256 : 1536 * m) + 4 * r);
                                auto dot = vmlaq_s32(vmulq_s32(lo, sl), hi, sh);
                                v[r] = vfmaq_f32(v[r], vcvtq_f32_s32(dot),
                                                 vmulq_n_f32(vld1q_f32(s.d), q.d));
                                bias[r] =
                                    vmlaq_n_s32(bias[r], ml, q.bsums[2 * g] + q.bsums[2 * g + 1]);
                                bias[r] = vmlaq_n_s32(bias[r], mh,
                                                      q.bsums[2 * g + 2] + q.bsums[2 * g + 3]);
                            }
                        }
                        for (int r = 0; r < 4; r++) {
                            auto corr = vmulq_f32(vcvtq_f32_s32(bias[r]),
                                                  vmulq_n_f32(vld1q_f32(s.m), x[rr + r][b].d));
                            v[r] = vsubq_f32(v[r], corr);
                        }

                        for (int r = 0; r < 4; r++)
                            vst1q_f32(result + (rr + r) * N + j, v[r]);
                    }
            }
    }
    void bench() {
        for (int m : {32}) {
            for (auto &l : layers) {
                require(l.input.size() == 64 * H && l.expected.size() == 64 * N, "capture");
                for (int r = 0; r < m; r++) {
                    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)
                        ->from_float(l.input.data() + r * H, x[r], H);
                    for (int b = 0; b < B; b++)
                        memcpy(a + r * H + 256 * b, x[r][b].qs, 256);
                }
                int iter = 0;
                for (char c : string(ctx ? "SFVSFVFVSVSF" : "SFV")) {
                    reset(m, true);
                    mode = c;
                    running = &l;
                    memset(result, 255, m * N * sizeof(float));
                    auto begin = Clock::now();
                    if (ctx)
                        require(!g1w8_planes(m, ctx, a, &marker, mode != 'S' ? l.wide : l.pack),
                                "micro");
                    else
                        for (int idx = 0; idx < 3; idx++)
                            consume(idx, idx * 1536, m, nullptr);
                    double total = ms(begin);
                    for (int r = 0; r < m; r++)
                        require(
                            !memcmp(result + r * N, l.expected.data() + r * N, N * sizeof(float)),
                            "projection mismatch");
                    running = nullptr;
                    if (ctx) {
                        double sub = 0, fence = 0, reduce = 0;
                        uint64_t hits = 0, misses = 0;
                        for (int i = 0; i < 3; i++) {
                            sub += lx_phase[i][3];
                            fence += lx_phase[i][4];
                            reduce += worker[i];
                            hits += lx_hits[i];
                            misses += lx_misses[i];
                        }
                        require(hits + misses == (mode != 'S' ? 72 : 144), "micro commands");
                        cout << "micro " << m << " " << l.name << " " << iter++ << " " << c << " "
                             << total << " " << sub / 3 << " " << fence / 3 << " " << reduce / 3
                             << " " << hits << " " << misses << endl;
                    }
                }
            }
            cout << "checked " << m << endl;
        }
    }
    void consume(int idx, int first, int m, const int32_t *ob) {
        auto t = Clock::now();
        require(idx >= 0 && idx < 3 && first == idx * 1536 && m == rows, "cube");
        if (schedule == 1) {
            auto arrived = ready.fetch_add(1, memory_order_acq_rel);
            require(arrived < 3, "duplicate worker");
            if (arrived == 2)
                running->gpu->submit_work();
        }
        completed[idx] = t;
        vector<int32_t> cube;
        if (!ob) {
            int span = mode != 'S' ? 64 : 32;
            cube.resize(H / span * 1536 * m);
            for (int g = 0; g < H / span; g++)
                for (int j = 0; j < 1536; j++)
                    for (int r = 0; r < m; r++) {
                        int sum = 0;
                        for (int k = 0; k < span; k++)
                            sum += running->matrix[packed_index(first + j, g * span + k)] *
                                   a[r * H + g * span + k];
                        cube[(g * 1536 + j / 4 * 4) * m + r * 4 + j % 4] = sum;
                    }
            ob = cube.data();
        }
        if (mode == 'V')
            tiled<false, true, true>(first, m, ob);
        else if (mode == 'F')
            tiled<false, true>(first, m, ob);
        else if (mode == 'S')
            tiled<true>(first, m, ob);
        else
            tiled<false>(first, m, ob);
        worker[idx] += ms(t);
    }
    void start(Layer &l, ggml_tensor *t) {
        auto begin = Clock::now();
        auto src = t->src[1];
        require(!running && t->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 &&
                    src->ne[0] == H && ggml_is_contiguous(src) && ggml_is_contiguous(t),
                "source");
        source = src;
        running = &l;
        int *gpu = (int *)l.gpu->ptr[0];
        gpu[0] = rows;
        for (int r = 0; r < rows; r++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)
                ->from_float((float *)src->data + r * H, x[r], H);
            int *buf = gpu + 1 + 438 * r;
            for (int b = 0; b < B; b++) {
                auto &q = x[r][b];
                memcpy(a + r * H + 256 * b, q.qs, 256);
                memcpy(buf + 384 + b, &q.d, 4);
                for (int g = 0; g < 8; g++)
                    buf[390 + b * 8 + g] = q.bsums[2 * g] + q.bsums[2 * g + 1];
            }
            memcpy(buf, a + r * H, H);
        }
        ready = 0;
        if (!schedule)
            l.gpu->submit_work();
        if (ctx)
            pending = async(launch::async, [this, &l] {
                auto begin = Clock::now();
                dispatch = begin;
                int rc = g1w8_planes(rows, ctx, a, &marker, mode != 'S' ? l.wide : l.pack);
                device += ms(begin);
                if (!rc) {
                    auto ends = minmax_element(completed, completed + 3);
                    window += chrono::duration<double, milli>(*ends.second - dispatch).count();
                    skew += chrono::duration<double, milli>(*ends.second - *ends.first).count();
                    if (schedule == 2)
                        l.gpu->submit_work();
                }
                return rc;
            });
        sent = Clock::now();
        prep += ms(begin);
        calls++;
    }
    void finish(Layer &l) {
        auto t = Clock::now();
        if (!schedule)
            l.gpu->finish_work();
        if (ctx)
            require(!pending.get(), "planes");
        else
            for (int i = 0; i < 3; i++)
                consume(i, i * 1536, rows, nullptr);
        if (schedule == 1)
            require(ready == 3, "last fence");
        if (schedule) {
            if (!ctx && schedule == 2)
                l.gpu->submit_work();
            l.gpu->finish_work();
        }
        gpu_ms += l.gpu->measured;
        wait += ms(t);
        merging = Clock::now();
    }
};
Head *active = nullptr;
extern "C" void lx_consume(int idx, int first, int m, const int32_t *ob) {
    active->consume(idx, first, m, ob);
}
int hook(ggml_tensor *t, int ith, int phase) {
    auto &h = *active;
    if (t->ne[1] < h.rows)
        return 0;
    for (auto &l : h.layers) {
        if (h.early && l.gate == t->src[0]->name) {
            if (!ith)
                h.start(l, t);
            return 0;
        }
        if (l.name != t->src[0]->name)
            continue;
        if (!phase && !ith) {
            if (!h.early)
                h.start(l, t);
            require(h.running == &l && h.source == t->src[1] && t->src[0]->type == GGML_TYPE_Q4_K,
                    "gate/up mismatch");
            h.lead += ms(h.sent);
        }
        if (phase == 1 && !ith)
            h.finish(l);
        if (phase == 2) {
            for (int r = ith; r < h.rows; r += 4) {
                float *dst = (float *)t->data + r * F;
                memcpy(dst, h.result + r * N, N * 4);
                memcpy(dst + N, (float *)l.gpu->ptr[2] + r * G, G * 4);
            }
        }
        if (phase == 3 && !ith) {
            h.merge += ms(h.merging);
            h.running = nullptr;
        }
        return h.rows;
    }
    return 0;
}

static int capture(ggml_tensor *t, int ith, int phase) {
    for (auto &l : active->layers)
        if (l.name == t->src[0]->name) {
            if (!ith) {
                auto a = t->src[1];
                require(t->ne[1] == 64 && a->ne[0] == H && a->ne[1] == 64 &&
                            a->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(a) && ggml_is_contiguous(t),
                        "capture shape");
                if (!phase) {
                    auto p = (float *)a->data;
                    l.input.assign(p, p + 64 * H);
                } else {
                    l.expected.resize(64 * N);
                    for (int r = 0; r < 64; r++)
                        memcpy(l.expected.data() + r * N, (float *)t->data + r * F,
                               N * sizeof(float));
                }
            }
            return -1;
        }
    return 0;
}
