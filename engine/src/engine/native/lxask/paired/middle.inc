// SPDX-License-Identifier: AGPL-3.0-only
#include <arm_neon.h>
#include <cmath>
#include <numeric>
constexpr int V = 151936, H = 1536, F = 8960, N = 4608, G = F - N, B = 6;
constexpr int W = 1152, J = H * 8;
extern "C" uint64_t lx_hits[3], lx_misses[3];
// A scaled nibble is in [0,945]. Eight signed INT8 lanes suffice.
// The dot sums all eight pieces with eight copies of the same input.
static void expand_pair(int8_t *dst, int k, int w) {
    require(w >= 0 && w <= 945, "scaled nibble");
    for (int t = 0; t < 8; t++)
        dst[k + 64 * t] = w / 8 + (t < w % 8);
}
struct Layer {
    vector<float> input, expected;
    string name, gate;
    unique_ptr<IntegerQueue> gpu;
    void *wide[4]{}, *base = nullptr;
    vector<int8_t> expanded;
    vector<int8_t> odd;
    vector<int8_t> matrix;
    struct Scale {
        float d[4], m[4];
        int16_t mins[8][4];
        int delta[4][4];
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
        odd.resize(N * H);
        scales.resize(N / 4 * B);
        for (int j = 0; j < N; j++)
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
                        matrix[j * H + u] = v;
                        if (g % 2)
                            odd[((j / 4 * 24 + u / 64) * 8 + k / 4) * 16 + j % 4 * 4 + k % 4] = v;
                    }
                }
            }
        for (auto &s : scales)
            for (int c = 0; c < 4; c++) {
                for (int g = 0; g < 8; g++)
                    s.mins[g][c] = s.mn[g][c];
                for (int g = 0; g < 8; g += 2)
                    s.delta[g / 2][c] = s.sc[g + 1][c] - s.sc[g][c];
            }
        expanded.resize(N * J);
        for (int j = 0; j < N; j++)
            for (int k = 0; k < H; k++) {
                auto &s = scales[j / 4 * B + k / 256];
                expand_pair(expanded.data() + j * J + k / 64 * 512, k % 64,
                            matrix[j * H + k] * s.sc[k / 32 % 8][j % 4]);
            }
        if (ctx) {
            base = g1w8_rocket_i8_weights_pack_gw(ctx, 32, H, N, matrix.data(), 64);
            require(base, "base pack");
            for (int i = 0; i < 4; i++) {
                wide[i] =
                    g1w8_rocket_i8_weights_pack_gw(ctx, 32, J, W, expanded.data() + i * W * J, 512);
                require(wide[i], "expanded pack");
            }
            vector<int8_t>().swap(expanded);
        }
    }
};
struct Head {
    void *ctx = nullptr;
    Layer layers[3];
    int rows = 32, m = 32, part = 0;
    char mode = 'R';
    bool exact = false, checking = false, edges = false;
    int calls[2]{}, passes = 0;
    double prepare[2]{}, device[2]{}, wait[2]{}, merge[2]{};
    const int32_t *mapped[3]{};
    vector<int32_t> simulated[3];
    block_q8_K x[64][B];
    int16_t sums[64][B][8];
    int8_t a[64 * H], expanded[32 * J];
    int32_t marker = 0;
    float result[32 * N];
    future<int> pending;
    Layer *running = nullptr;
    const ggml_tensor *source = nullptr;
    Clock::time_point merging;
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
                g1w8_rocket_i8_weights_free(ctx, l.base);
                for (auto bank : l.wide)
                    g1w8_rocket_i8_weights_free(ctx, bank);
            }
            g1w8_rocket_i8_ctx_free(ctx);
        }
    }
    void reset(char code) {
        require(!running, "in flight");
        mode = code;
        passes = 0;
        for (int i = 0; i < 2; i++) {
            calls[i] = 0;
            prepare[i] = device[i] = wait[i] = merge[i] = 0;
        }
        memset(lx_hits, 0, sizeof lx_hits);
        memset(lx_misses, 0, sizeof lx_misses);
    }
    void report(int steps) {
        require(calls[0] == (mode == 'D' ? 0 : 3) &&
                    calls[1] == ((mode == 'D' || mode == 'F') ? 3 * (steps - 1) : 0),
                "coverage");
        require(!running && passes == (mode == 'R' ? 1 : 4) * (calls[0] + calls[1]), "pass count");
        uint64_t hits = accumulate(lx_hits, lx_hits + 3, 0ULL);
        uint64_t misses = accumulate(lx_misses, lx_misses + 3, 0ULL);
        if (ctx)
            require(hits + misses == 72ULL * passes, "task count");
        cout << "profile " << mode << " " << passes << " " << hits << " " << misses;
        for (int i = 0; i < 2; i++)
            cout << " " << calls[i] << " " << prepare[i] << " " << device[i] << " " << wait[i]
                 << " " << merge[i];
        cout << endl;
    }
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
    void baseline(int first, const int32_t *ob, int lane, float *dst, int stride) {
        constexpr int offset = 0;
        int width = 256 / m;
        for (int panel = first + (lane < 0 ? 0 : lane * 384);
             panel < first + (lane < 0 ? 1536 : (lane + 1) * 384); panel += width)
            for (int b = 0; b < B; b++) {
                for (int j = panel; j < panel + width; j += 4)
                    for (int rr = 0; rr < m; rr += 4) {
                        float32x4_t v[4]{};
                        if (b)
                            for (int r = 0; r < 4; r++)
                                v[r] = vld1q_f32(dst + (rr + r) * stride + j + offset);
                        auto &s = running->scales[(j + offset) / 4 * B + b];
                        int32x4_t bias[4]{};
                        for (int g = 0; g < 8; g += 2) {
                            auto sl = vld1q_s32(s.sc[g]), sh = vld1q_s32(s.sc[g + 1]);

                            int u = b * 8 + g;
                            const int32_t *p = ob + (u / 2 * 1536 + j - first) * m + rr * 4;
                            int32x4_t correction[4]{};
                            {
                                sh = vld1q_s32(s.delta[g / 2]);
                                odd_four(j + offset, u / 2, rr, correction);
                            }
                            for (int r = 0; r < 4; r++) {
                                auto &q = x[rr + r][b];
                                auto lo = vld1q_s32(p + 4 * r);
                                auto hi = correction[r];
                                auto dot = vmlaq_s32(vmulq_s32(lo, sl), hi, sh);
                                v[r] = vfmaq_f32(v[r], vcvtq_f32_s32(dot),
                                                 vmulq_n_f32(vld1q_f32(s.d), q.d));
                            }
                        }
                        for (int r = 0; r < 4; r++) {
                            {
                                auto z = vld1q_s16(sums[rr + r][b]);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[0]), z, 0);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[1]), z, 1);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[2]), z, 2);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[3]), z, 3);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[4]), z, 4);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[5]), z, 5);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[6]), z, 6);
                                bias[r] = vmlal_laneq_s16(bias[r], vld1_s16(s.mins[7]), z, 7);
                            }
                            auto corr = vmulq_f32(vcvtq_f32_s32(bias[r]),
                                                  vmulq_n_f32(vld1q_f32(s.m), x[rr + r][b].d));
                            v[r] = vsubq_f32(v[r], corr);
                        }

                        for (int r = 0; r < 4; r++)
                            vst1q_f32(dst + (rr + r) * stride + j + offset, v[r]);
                    }
            }
    }
    void inputs(const float *src, int n, bool use_wide) {
        rows = n;
        m = max(4, n);
        exact = use_wide;
        for (int r = 0; r < m; r++) {
            if (r < n)
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(src + r * H, x[r], H);
            else
                memset(x[r], 0, sizeof x[r]);
            for (int b = 0; b < B; b++) {
                auto &q = x[r][b];
                memcpy(a + r * H + 256 * b, q.qs, 256);
                for (int g = 0; g < 8; g++)
                    sums[r][b][g] = q.bsums[2 * g] + q.bsums[2 * g + 1];
            }
        }
        if (exact)
            repeat();
    }
    void repeat() {
        for (int r = 0; r < m; r++)
            for (int u = 0; u < 24; u++)
                for (int t = 0; t < 8; t++)
                    memcpy(expanded + r * J + u * 512 + t * 64, a + r * H + u * 64, 64);
    }
    // Independent unexpanded integer oracle, including signed input extremes.
    static int edge_weight(int j, int k) {
        int v = j % 4;
        return v == 0   ? 945
               : v == 1 ? 0
               : v == 2 ? (k % 64 < 32 ? 15 * 63 : 15)
                        : ((k * 7 + j) % 16) * ((k / 32 + j) % 64);
    }
    int reference(int j, int u, int r) {
        int sum = 0;
        for (int k = u * 64; k < (u + 1) * 64; k++) {
            int w = edges ? edge_weight(j, k)
                          : running->matrix[j * H + k] *
                                running->scales[j / 4 * B + k / 256].sc[k / 32 % 8][j % 4];
            sum += int(a[r * H + k]) * w;
        }
        return sum;
    }
    void consume(int idx, int first, int count, const int32_t *ob) {
        int width = exact ? 384 : 1536, span = exact ? 512 : 64, base = part * W + first;
        require(idx >= 0 && idx < 3 && first == idx * width && count == m, "layout");
        if (!ob) {
            auto &cube = simulated[idx];
            cube.resize(24 * width * m);
            for (int u = 0; u < 24; u++)
                for (int j = 0; j < width; j++)
                    for (int r = 0; r < m; r++) {
                        auto w = (exact ? running->expanded.data() : running->matrix.data()) +
                                 (base + j) * 24 * span + u * span;
                        auto q = (exact ? expanded : a) + (r * 24 + u) * span;
                        int32x4_t sum{};
                        for (int k = 0; k < span; k += 16)
                            sum = vdotq_s32(sum, vld1q_s8(w + k), vld1q_s8(q + k));
                        cube[(u * width + j / 4 * 4) * m + r * 4 + j % 4] = vaddvq_s32(sum);
                    }
            ob = cube.data();
        }
        if (!exact) {
            mapped[idx] = ob;
            return;
        }
        if (checking)
            for (int u = 0; u < 24; u++)
                for (int j = 0; j < width; j++)
                    for (int r = 0; r < m; r++)
                        require(ob[(u * width + j / 4 * 4) * m + r * 4 + j % 4] ==
                                    reference(base + j, u, r),
                                "integer pair");
        if (edges)
            return;
        // Consume this synchronized output before the next submission reuses it.
        for (int j = 0; j < width; j += 4)
            for (int r = 0; r < rows; r++) {
                float32x4_t acc{};
                for (int b = 0; b < B; b++) {
                    auto &s = running->scales[(base + j) / 4 * B + b];
                    auto scale = vmulq_n_f32(vld1q_f32(s.d), x[r][b].d);
                    for (int pair = 0; pair < 4; pair++) {
                        auto z = vld1q_s32(ob + ((b * 4 + pair) * width + j) * m + r * 4);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(z), scale);
                    }
                    int32x4_t bias{};
                    for (int g = 0; g < 8; g++)
                        bias = vmlal_n_s16(bias, vld1_s16(s.mins[g]), sums[r][b][g]);
                    auto corr =
                        vmulq_f32(vcvtq_f32_s32(bias), vmulq_n_f32(vld1q_f32(s.m), x[r][b].d));
                    acc = vsubq_f32(acc, corr);
                }
                vst1q_f32(result + r * N + base + j, acc);
            }
    }
    int execute(void *test = nullptr) {
        auto begin = Clock::now();
        int parts = exact && !edges ? 4 : 1;
        for (part = 0; part < parts; part++) {
            passes++;
            if (ctx) {
                auto pack = edges ? test : exact ? running->wide[part] : running->base;
                int rc = g1w8_planes(m, ctx, exact ? expanded : a, &marker, pack);
                if (rc)
                    return rc;
            } else
                for (int i = 0; i < 3; i++)
                    consume(i, i * (exact ? 384 : 1536), m, nullptr);
        }
        device[rows == 1] += ms(begin);
        return 0;
    }
    void bench() {
        reset('A');
        checking = edges = exact = true;
        m = rows = 4;
        Layer test;
        running = &test;
        test.expanded.resize(W * J);
        for (int j = 0; j < W; j++)
            for (int k = 0; k < H; k++)
                expand_pair(test.expanded.data() + j * J + k / 64 * 512, k % 64, edge_weight(j, k));
        for (int k = 0; k < H; k++) {
            a[k] = -128;
            a[H + k] = 127;
            a[2 * H + k] = 0;
            a[3 * H + k] = (k % 2 ? 127 : -128);
        }
        repeat();
        void *pack = nullptr;
        if (ctx) {
            pack = g1w8_rocket_i8_weights_pack_gw(ctx, 32, J, W, test.expanded.data(), 512);
            require(pack, "test pack");
        }
        require(!execute(pack), "edges");
        if (ctx)
            g1w8_rocket_i8_weights_free(ctx, pack);
        cout << "edges " << W * 24 * 4 << endl;
        edges = false;
        for (auto &l : layers) {
            require(l.input.size() == 64 * H && l.expected.size() == 64 * F, "capture");
            running = &l;
            for (bool wide : {false, true}) {
                inputs(l.input.data(), 32, wide);
                memset(result, 255, sizeof result);
                require(!execute(), "warm");
                if (!wide)
                    for (int i = 0; i < 3; i++) {
                        require(mapped[i], "mapping");
                        baseline(i * 1536, mapped[i], -1, result, N);
                        mapped[i] = nullptr;
                    }
                for (int r = 0; r < 32; r++)
                    require(!memcmp(result + r * N, l.expected.data() + r * F, N * 4),
                            "projection");
            }
            cout << "checked " << l.name << " " << 32 * N * 24 << " " << 2 * 32 * N << endl;
        }
        require(passes == 16, "warm passes");
        checking = false;
        running = nullptr;
    }
    void start(Layer &l, ggml_tensor *t) {
        auto begin = Clock::now();
        auto src = t->src[1];
        require(!running && src->type == GGML_TYPE_F32 && src->ne[0] == H &&
                    ggml_is_contiguous(src) && ggml_is_contiguous(t),
                "source");
        running = &l;
        source = src;
        inputs((float *)src->data, t->ne[1] == 1 ? 1 : 32, mode != 'R');
        calls[rows == 1]++;
        pending = async(launch::async, [this] { return execute(); });
        prepare[rows == 1] += ms(begin);
    }
};
Head *active = nullptr;
extern "C" void lx_consume(int i, int first, int m, const int32_t *ob) {
    active->consume(i, first, m, ob);
}
int hook(ggml_tensor *t, int ith, int phase) {
    auto &h = *active;
    if (phase >= 6)
        return 0;
    bool decode = t->ne[1] == 1;
    if (decode ? (h.mode != 'D' && h.mode != 'F') : (t->ne[1] != 64 || h.mode == 'D'))
        return 0;
    for (auto &l : h.layers) {
        bool gate = l.gate == t->src[0]->name;
        if (!gate && l.name != t->src[0]->name)
            continue;
        if (gate) {
            if (!ith && !phase)
                h.start(l, t);
            return 0;
        }
        if (phase == 5)
            return 1;
        if (!phase && !ith)
            require(h.running == &l && t->src[1] == h.source && t->type == GGML_TYPE_F32,
                    "gate/up");
        if (phase == 1 && !ith) {
            auto t0 = Clock::now();
            require(!h.pending.get(), "provider");
            h.wait[decode] += ms(t0);
            h.merging = Clock::now();
        }
        if (phase == 2) {
            auto dst = (float *)t->data;
            if (h.exact) {
                for (int r = 0; r < h.rows; r++)
                    memcpy(dst + r * F + ith * N / 4, h.result + r * N + ith * N / 4, N);
            } else
                for (int i = 0; i < 3; i++) {
                    require(h.mapped[i], "mapped");
                    h.baseline(i * 1536, h.mapped[i], ith, dst, F);
                }
        }
        if (phase == 3 && !ith) {
            h.merge[decode] += ms(h.merging);
            h.running = nullptr;
            for (auto &ptr : h.mapped)
                ptr = nullptr;
        }
        return decode ? 1 : 32;
    }
    return 0;
}

static int capture(ggml_tensor *t, int ith, int phase) {
    if (phase >= 6 || t->ne[1] != 64)
        return 0;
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
                    l.expected.resize(64 * F);
                    for (int r = 0; r < 64; r++)
                        memcpy(l.expected.data() + r * F, (float *)t->data + r * F, F * 4);
                }
            }
            return -1;
        }
    return 0;
}
