// SPDX-License-Identifier: AGPL-3.0-only
#include <arm_neon.h>
#include <cmath>
#include <numeric>
constexpr int V = 151936, H = 1536, F = 8960, N = 4608, G = F - N, B = 6;
extern "C" uint64_t lx_hits[3], lx_misses[3];
extern "C" double lx_phase[3][6];
static double thread_ms() {
    timespec t{};
    require(!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t), "thread clock");
    return t.tv_sec * 1000. + t.tv_nsec * 1e-6;
}
struct Record {
    Clock::time_point begin;
    double elapsed = 0, gate = 0, up = 0;
    double cpu[4]{};
    bool started = false, ended = false;
};
struct Layer {
    vector<float> input, expected;
    string name, gate;
    unique_ptr<IntegerQueue> gpu;
    void *native = nullptr;
    void *banks[2]{};
    Record rec;
    string norm, last;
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
        norm = "attn_norm-" + to_string(id);
        last = "l_out-" + to_string(id);
        name = "blk." + to_string(id) + ".ffn_up.weight";
        gate = "blk." + to_string(id) + ".ffn_gate.weight";
        int idx = gguf_find_tensor(gg, name.c_str());
        auto t = ggml_get_tensor(meta, name.c_str());
        require(idx >= 0 && t && t->type == GGML_TYPE_Q4_K && t->ne[0] == H && t->ne[1] == F,
                "Q4_K projection");
        file.seekg(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx));
        gpu = make_unique<IntegerQueue>(64, G, 48);
        matrix.resize(2 * N * H);
        odd.resize(N * H);
        scales.resize(2 * N / 4 * B);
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
                        matrix[j * H + u] = v;
                        if (g % 2)
                            odd[((j / 4 * 24 + u / 64) * 8 + k / 4) * 16 + j % 4 * 4 + k % 4] = v;
                        if (j >= N)
                            ((int8_t *)gpu->ptr[1])[(u / 4 * G + j - N) * 4 + u % 4] = v;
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
            for (int i = 0; i < 2; i++) {
                banks[i] =
                    g1w8_rocket_i8_weights_pack_gw(ctx, 32, H, N, matrix.data() + i * N * H, 64);
                require(banks[i], "bank");
            }
            vector<int8_t> packed(N * H);
            for (int j = 0; j < N; j++)
                for (int k = 0; k < H; k++)
                    packed[(((j / 1536) * 48 + k / 32) * 1536 + j % 1536) * 32 + k % 32] =
                        matrix[j * H + k];
            native = g1w8_rocket_i8_weights_pack_gw(ctx, 32, H, N, packed.data(), 32);
            require(native, "native");
            matrix.resize(N * H);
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
    float result[64 * 2 * N];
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
                g1w8_rocket_i8_weights_free(ctx, l.native);
            }
            for (auto &l : layers)
                for (auto bank : l.banks)
                    g1w8_rocket_i8_weights_free(ctx, bank);
            g1w8_rocket_i8_ctx_free(ctx);
        }
    }
    string route = "MMM";
    bool narrow = false, fast = false, staged = false;
    static bool split_code(char c) {
        return c == 'M' || c == 'N' || c == 'G' || c == 'Y' || c == 'B';
    }
    int16_t sums[64][B][8];
    void sum32(int r, int b) {
        auto &q = x[r][b];
        for (int g = 0; g < 8; g++)
            sums[r][b][g] = q.bsums[2 * g] + q.bsums[2 * g + 1];
    }
    bool team = false, share = false;
    const int32_t *mapped[3]{};
    vector<int32_t> simulated[3];
    double team_cpu[4]{}, team_wall = 0;
    int shared_rows = 0;
    void reset(int n, bool ahead) {
        require(!mapped[0] && !mapped[1] && !mapped[2], "live mapping");
        memset(team_cpu, 0, sizeof team_cpu);
        team_wall = 0;
        shared_rows = 0;
        require(!running && n >= 4 && n <= 64 && !(n & (n - 1)), "mode");
        for (auto &l : layers)
            l.rec = {};
        reduction_cpu[0] = reduction_cpu[1] = reduction_cpu[2] = 0;
        pending_measure = nullptr;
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
        require(!running && calls == int(3 - count(route.begin(), route.end(), 'P')), "tiles");
        cout << "route " << route << " " << shared_rows << " " << team_wall << " "
             << accumulate(team_cpu, team_cpu + 4, 0.) << endl;
        for (auto &l : layers) {
            auto &r = l.rec;
            if (!r.started || !r.ended || r.elapsed <= r.gate + r.up)
                cerr << l.last << " " << r.started << " " << r.ended << " " << r.elapsed << " "
                     << r.gate << " " << r.up << endl;
            require(r.started && r.ended && r.gate > 0 && r.up > 0 && r.elapsed > r.gate + r.up,
                    "layer markers");
            cout << "layer " << l.last << " " << r.elapsed << " " << r.gate << " " << r.up;
            for (double c : r.cpu)
                cout << " " << c;
            cout << endl;
        }
        if (!calls)
            return;
        uint64_t hits = 0, misses = 0;
        double submit = 0, fence = 0;
        for (int i = 0; i < 3; i++) {
            hits += lx_hits[i];
            misses += lx_misses[i];
            submit += lx_phase[i][3];
            fence += lx_phase[i][4];
        }
        if (ctx)
            require(hits + misses ==
                        uint64_t((calls + count_if(route.begin(), route.end(), split_code)) * 72),
                    "commands");
        if (ctx)
            require(window > 0 && gpu_ms == 0 && skew >= 0, "timers");
        cout << "timing " << schedule << " " << gpu_ms << " " << window << " " << skew << " "
             << accumulate(reduction_cpu, reduction_cpu + 3, 0.) << endl;
        cout << "profile " << rows << " " << early << " " << calls << " " << prep << " " << device
             << " " << lead << " " << wait << " " << merge << " "
             << (worker[0] + worker[1] + worker[2]) / 3 << " " << submit / 3 << " " << fence / 3
             << " " << hits << " " << misses << endl;
    }
    int schedule = 0, bank = 0;
    int parts() const { return schedule == 2 ? 2 : 1; }
    bool control = false;
    double reduction_cpu[3]{};
    double *pending_measure = nullptr;
    Clock::time_point measured;
    void mark(ggml_tensor *t, int phase) {
        if (phase == 6 && pending_measure) {
            *pending_measure = ms(measured);
            pending_measure = nullptr;
        }
        if (t->ne[1] != 64)
            return;
        for (auto &l : layers) {
            auto &r = l.rec;
            if (phase == 7 && l.norm == t->name) {
                require(!r.started, "duplicate layer");
                r.begin = Clock::now();
                r.started = true;
            }
            if (phase != 6)
                continue;
            if (l.last == t->name) {
                pending_measure = &r.elapsed;
                measured = r.begin;
                r.ended = true;
            }
            if (t->op == GGML_OP_MUL_MAT) {
                auto name = t->src[0]->name;
                if (l.gate == name || l.name == name) {
                    pending_measure = l.gate == name ? &r.gate : &r.up;
                    measured = Clock::now();
                }
            }
        }
    }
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
    void tiled(int first, int m, const int32_t *ob, int lane = -1, float *dst = nullptr) {
        if (staged)
            return kernel<true, true, true>(first, m, ob, lane, dst);
        if (narrow) {
            if (fast)
                return kernel<true, true>(first, m, ob, lane, dst);
            return kernel<true, false>(first, m, ob, lane, dst);
        }
        if (fast)
            return kernel<false, true>(first, m, ob, lane, dst);
        kernel<false, false>(first, m, ob, lane, dst);
    }
    template <bool split, bool compact, bool stage = false>
    void kernel(int first, int m, const int32_t *ob, int lane, float *dst) {
        int offset = dst ? 0 : bank * N;
        int stride = dst ? F : 2 * N;
        if (!dst)
            dst = result;
        int width = 256 / m;
        for (int panel = first + (lane < 0 ? 0 : lane * 384);
             panel < first + (lane < 0 ? 1536 : (lane + 1) * 384); panel += width)
            for (int b = 0; b < B; b++) {
                alignas(64) int32_t buf[8 * 256];
                if constexpr (stage)
                    for (int g = 0; g < 8; g++)
                        memcpy(buf + 256 * g, ob + ((b * 8 + g) * 1536 + panel - first) * m,
                               256 * sizeof(int32_t));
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
                            auto ml = vld1q_s32(s.mn[g]), mh = vld1q_s32(s.mn[g + 1]);
                            int u = b * 8 + g;
                            const int32_t *p =
                                stage ? buf + g * 256 + (j - panel) * m + rr * 4
                                      : ob + ((split ? u : u / 2) * 1536 + j - first) * m + rr * 4;
                            int32x4_t correction[4]{};
                            if constexpr (!split) {
                                sh = compact ? vld1q_s32(s.delta[g / 2]) : vsubq_s32(sh, sl);
                                odd_four(j + offset, u / 2, rr, correction);
                            }
                            for (int r = 0; r < 4; r++) {
                                auto &q = x[rr + r][b];
                                auto lo = vld1q_s32(p + 4 * r);
                                auto hi = split ? vld1q_s32(p + (stage ? 256 : 1536 * m) + 4 * r)
                                                : correction[r];
                                auto dot = vmlaq_s32(vmulq_s32(lo, sl), hi, sh);
                                v[r] = vfmaq_f32(v[r], vcvtq_f32_s32(dot),
                                                 vmulq_n_f32(vld1q_f32(s.d), q.d));
                                if constexpr (!compact) {
                                    bias[r] = vmlaq_n_s32(bias[r], ml,
                                                          q.bsums[2 * g] + q.bsums[2 * g + 1]);
                                    bias[r] = vmlaq_n_s32(bias[r], mh,
                                                          q.bsums[2 * g + 2] + q.bsums[2 * g + 3]);
                                }
                            }
                        }
                        for (int r = 0; r < 4; r++) {
                            if constexpr (compact) {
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
    int planes(Layer &l) {
        for (bank = 0; bank < parts(); bank++) {
            dispatch = Clock::now();
            if (ctx) {
                int rc = g1w8_planes(rows, ctx, a, &marker, narrow ? l.native : l.banks[bank]);
                if (rc)
                    return rc;
            } else
                for (int i = 0; i < 3; i++)
                    consume(i, i * 1536, rows, nullptr);
            auto ends = minmax_element(completed, completed + 3);
            window += chrono::duration<double, milli>(*ends.second - dispatch).count();
            skew += chrono::duration<double, milli>(*ends.second - *ends.first).count();
        }
        return 0;
    }
    // Exact integer folding requires a common scale and a representable span.
    void screen(Layer &l) {
        int fit = 0;
        for (int j = 0; j < N; j++)
            for (int b = 0; b < B; b++)
                for (int g = 0; g < 8; g += 2) {
                    auto &s = l.scales[j / 4 * B + b];
                    int c = j % 4;
                    int d = max(1, std::gcd(s.sc[g][c], s.sc[g + 1][c]));
                    int low = 10000, high = 0;
                    for (int k = 0; k < 64; k++) {
                        int w = l.matrix[j * H + b * 256 + 32 * g + k] * s.sc[g + k / 32][c] / d;
                        low = min(low, w);
                        high = max(high, w);
                    }
                    fit += high - low <= 255;
                }
        cout << "fold " << l.name << " " << fit << " " << N * B * 4 << endl;
        // Offline screen only. Reconstruct from Q4_K, keep Q8_K activations.
        for (int span : {32, 64, 128}) {
            double err = 0, ref = 0, peak = 0;
            int n = 0;
            for (int i = 0; i < N / 16; i++) {
                int j = i * 16 + i % 16, c = j % 4;
                float out[32]{};
                for (int b = 0; b < B; b++)
                    for (int h = 0; h < 256; h += span) {
                        auto &s = l.scales[j / 4 * B + b];
                        float w[128], top = 0;
                        for (int k = 0; k < span; k++) {
                            int g = (h + k) / 32;
                            w[k] = s.d[c] * s.sc[g][c] * l.matrix[j * H + b * 256 + h + k] -
                                   s.m[c] * s.mn[g][c];
                            top = max(top, abs(w[k]));
                        }
                        if (!top)
                            continue;
                        float scale = top / 127;
                        int8_t q[128];
                        for (int k = 0; k < span; k++)
                            q[k] = lrintf(w[k] / scale);
                        for (int r = 0; r < 32; r++) {
                            int dot = 0;
                            for (int k = 0; k < span; k++)
                                dot += q[k] * x[r][b].qs[h + k];
                            out[r] += dot * (scale * x[r][b].d);
                        }
                    }
                for (int r = 0; r < 32; r++) {
                    double y = l.expected[r * F + j], e = out[r] - y;
                    require(std::isfinite(e), "screen");
                    err += e * e;
                    ref += y * y;
                    peak = max(peak, abs(e));
                    n++;
                }
            }
            require(ref > 0, "reference");
            cout << "screen " << l.name << " " << span << " " << n << " " << sqrt(err / n) << " "
                 << sqrt(err / ref) << " " << peak << endl;
        }
    }
    void bench() {
        for (int m : {16, 32, 64}) {
            for (auto &l : layers) {
                require(l.input.size() == 64 * H && l.expected.size() == 64 * F, "capture");
                narrow = fast = staged = false;
                reset(m, true);
                schedule = 2;
                running = &l;
                for (int r = 0; r < m; r++) {
                    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)
                        ->from_float(l.input.data() + r * H, x[r], H);
                    for (int b = 0; b < B; b++) {
                        sum32(r, b);
                        memcpy(a + r * H + 256 * b, x[r][b].qs, 256);
                    }
                }
                memset(result, 255, m * 2 * N * sizeof(float));
                require(!planes(l), "warm");
                for (int r = 0; r < m; r++) {
                    require(
                        !memcmp(result + r * 2 * N, l.expected.data() + r * F, F * sizeof(float)),
                        "projection mismatch");
                    for (int j = F; j < 2 * N; j++)
                        require(result[r * 2 * N + j] == 0, "padding");
                }
                if (ctx)
                    require(accumulate(lx_hits, lx_hits + 3, 0ULL) +
                                    accumulate(lx_misses, lx_misses + 3, 0ULL) ==
                                144,
                            "warm tasks");
                running = nullptr;
                reset(m, true);
                schedule = 1;
                narrow = fast = true;
                running = &l;
                memset(result, 255, m * 2 * N * sizeof(float));
                require(!planes(l), "native warm");
                for (int r = 0; r < m; r++)
                    require(
                        !memcmp(result + r * 2 * N, l.expected.data() + r * F, N * sizeof(float)),
                        "native mismatch");
                if (ctx)
                    require(accumulate(lx_hits, lx_hits + 3, 0ULL) +
                                    accumulate(lx_misses, lx_misses + 3, 0ULL) ==
                                144,
                            "native tasks");
                if (m == 32)
                    screen(l);
                running = nullptr;
            }
            cout << "checked " << m << endl;
        }
    }
    void consume(int idx, int first, int m, const int32_t *ob) {
        auto t = Clock::now();
        double cpu = thread_ms();
        require(idx >= 0 && idx < 3 && first == idx * 1536 && m == rows, "cube");
        completed[idx] = t;
        auto &cube = simulated[idx];
        if (!ob) {
            int span = narrow ? 32 : 64;
            cube.resize(H / span * 1536 * m);
            for (int g = 0; g < H / span; g++)
                for (int j = 0; j < 1536; j++)
                    for (int r = 0; r < m; r++) {
                        auto w = running->matrix.data() + (bank * N + first + j) * H + g * span;
                        auto q = a + r * H + g * span;
                        int32x4_t sum{};
                        for (int k = 0; k < span; k += 16)
                            sum = vdotq_s32(sum, vld1q_s8(w + k), vld1q_s8(q + k));
                        cube[(g * 1536 + j / 4 * 4) * m + r * 4 + j % 4] = vaddvq_s32(sum);
                    }
            ob = cube.data();
        }
        // The scratch belongs to this context. No new submit, eviction
        // or unmap until phase 3, after the four-way GGML barrier.
        if (team) {
            require(bank == 0 && parts() == 1 && !mapped[idx], "deferred slot");
            mapped[idx] = ob;
            return;
        }
        tiled(first, m, ob);
        worker[idx] += ms(t);
        reduction_cpu[idx] += thread_ms() - cpu;
    }
    void start(Layer &l, ggml_tensor *t) {
        auto begin = Clock::now();
        auto src = t->src[1];
        require(!running && t->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 &&
                    src->ne[0] == H && ggml_is_contiguous(src) && ggml_is_contiguous(t),
                "source");
        source = src;
        running = &l;
        int *gpu = schedule ? nullptr : (int *)l.gpu->ptr[0];
        if (gpu)
            gpu[0] = rows;
        if (share)
            shared_rows += rows;
        for (int r = 0; r < rows; r++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)
                ->from_float((float *)src->data + r * H, x[r], H);
            int *buf = gpu ? gpu + 1 + 438 * r : nullptr;
            for (int b = 0; b < B; b++) {
                auto &q = x[r][b];
                memcpy(a + r * H + 256 * b, q.qs, 256);
                if (fast)
                    sum32(r, b);
                if (!buf)
                    continue;
                memcpy(buf + 384 + b, &q.d, 4);
                for (int g = 0; g < 8; g++)
                    buf[390 + b * 8 + g] = q.bsums[2 * g] + q.bsums[2 * g + 1];
            }
            if (buf)
                memcpy(buf, a + r * H, H);
        }
        if (!schedule)
            l.gpu->submit_work();
        if (ctx)
            pending = async(launch::async, [this, &l] {
                auto begin = Clock::now();
                int rc = planes(l);
                device += ms(begin);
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
            require(!planes(l), "simulation");
        if (!schedule)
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
    if (phase == 6 || phase == 7) {
        h.mark(t, phase);
        return 0;
    }
    if (t->ne[1] != 64)
        return 0;
    for (auto &l : h.layers) {
        bool gate = l.gate == t->src[0]->name;
        if (!gate && l.name != t->src[0]->name)
            continue;
        char code = h.route[&l - h.layers];
        if (phase == 5)
            return h.schedule == 1;
        if (phase == 10)
            return h.share;
        if (phase == 8 || phase == 9) {
            l.rec.cpu[ith] += (phase == 8 ? -1 : 1) * thread_ms();
            return 0;
        }
        if (code == 'P')
            return 0;
        if (gate) {
            if (!ith) {
                h.rows = code == 'B' ? 16 : code == 'Y' ? 64 : 32;
                h.schedule = 1;
                h.team = true;
                h.share = false;
                h.narrow = h.split_code(code);
                h.fast = code != 'D' && code != 'M';
                h.staged = code == 'G';
                h.start(l, t);
            }
            return 0;
        }
        if (!phase && !ith) {
            if (!h.early)
                h.start(l, t);
            require(h.running == &l && h.source == t->src[1] && t->src[0]->type == GGML_TYPE_Q4_K,
                    "gate/up mismatch");
            h.lead += ms(h.sent);
        }
        if (phase == 1 && !ith)
            h.finish(l);
        if (phase == 2 && h.team) {
            double begin = thread_ms();
            for (int i = 0; i < 3; i++) {
                require(h.mapped[i], "missing slot");
                h.tiled(i * 1536, h.rows, h.mapped[i], ith, (float *)t->data);
            }
            if (!h.schedule)
                for (int r = ith; r < h.rows; r += 4)
                    memcpy((float *)t->data + r * F + N, (float *)l.gpu->ptr[2] + r * G, G * 4);
            h.team_cpu[ith] += thread_ms() - begin;
        } else if (phase == 2) {
            for (int r = ith; r < h.rows; r += 4) {
                float *dst = (float *)t->data + r * F;
                memcpy(dst, h.result + r * 2 * N, N * 4);
                if (!h.schedule)
                    memcpy(dst + N, (float *)l.gpu->ptr[2] + r * G, G * 4);
                if (h.schedule == 2)
                    memcpy(dst + N, h.result + r * 2 * N + N, G * 4);
            }
        }
        if (phase == 3 && !ith) {
            auto elapsed = ms(h.merging);
            h.merge += elapsed;
            if (h.team) {
                h.team_wall += elapsed;
                for (auto &ptr : h.mapped)
                    ptr = nullptr;
            }
            h.running = nullptr;
        }
        return h.rows;
    }
    return 0;
}

static int capture(ggml_tensor *t, int ith, int phase) {
    if (phase >= 6)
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
