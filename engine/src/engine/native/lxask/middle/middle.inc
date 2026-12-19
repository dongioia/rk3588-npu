// SPDX-License-Identifier: AGPL-3.0-only
#include <arm_neon.h>
constexpr int V = 151936, H = 1536, F = 8960, N = 4608, G = F - N, B = 6;
#ifdef LX_WIDE
extern "C" uint64_t lx_hits[3], lx_misses[3];
#endif
extern "C" double lx_phase[3][6];
struct Layer {
    string name;
    unique_ptr<IntegerQueue> gpu;
    void *pack = nullptr;
    vector<int8_t> matrix;
    struct Scale {
        float d[4], m[4];
        int sc[8][4], mn[8][4];
    };
    vector<Scale> scales;
    void init(int id, gguf_context *gg, ggml_context *meta, ifstream &file, void *ctx) {
        name = "blk." + to_string(id) + ".ffn_up.weight";
        int idx = gguf_find_tensor(gg, name.c_str());
        auto t = ggml_get_tensor(meta, name.c_str());
        require(idx >= 0 && t && t->type == GGML_TYPE_Q4_K && t->ne[0] == H && t->ne[1] == F,
                "Q4_K projection");
        file.seekg(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx));
        gpu = make_unique<IntegerQueue>(4, G, 48);
        matrix.resize(N * H);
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
                        if (j < N)
                            matrix[j * H + u] = v;
                        else
                            ((int8_t *)gpu->ptr[1])[(u / 4 * G + j - N) * 4 + u % 4] = v;
                    }
                }
            }
        if (ctx) {
            pack = g1w8_rocket_i8_weights_pack_gw(ctx, 4, H, N, matrix.data(), 32);
            require(pack, "pack");
            matrix.clear();
            matrix.shrink_to_fit();
        }
    }
};
struct Head {
    void *ctx = nullptr;
    Layer layers[3];
    block_q8_K x[4][B];
    int8_t a[4 * H];
    int32_t raw[48 * 4 * N];
    future<int> pending;
    int calls = 0;
    double prep = 0, device = 0, wait = 0, reduce = 0;
    Head(const char *file, bool rocket) {
        if (rocket) {
#ifdef LX_WIDE
            require(!getenv("ROCKET_INT8_FP32_OUT") && !getenv("ROCKET_INT8_DEQ"), "raw INT8 only");
            require(!setenv("ROCKET_MM_NT", "1536", 1), "tile width");
#endif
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
            for (auto &l : layers)
                g1w8_rocket_i8_weights_free(ctx, l.pack);
            g1w8_rocket_i8_ctx_free(ctx);
        }
    }
    void reset() {
#ifdef LX_WIDE
        memset(lx_hits, 0, sizeof lx_hits);
        memset(lx_misses, 0, sizeof lx_misses);
#endif
        memset(lx_phase, 0, sizeof lx_phase);
        calls = 0;
        prep = device = wait = reduce = 0;
    }
    void report() {
        if (ctx) {
            for (int i = 0; i < 3; i++) {
#ifdef LX_WIDE
                require(lx_hits[i] == uint64_t(calls) * 48 && lx_misses[i] == 0, "command cache");
                cout << "reuse " << i << " " << lx_hits[i] << " " << lx_misses[i] << endl;
#endif
                cout << "worker " << i;
                for (double t : lx_phase[i])
                    cout << " " << t;
                cout << endl;
            }
            for (auto &fd : filesystem::directory_iterator("/proc/self/fdinfo")) {
                ifstream f(fd.path());
                string line;
                bool rocket = false;
                while (getline(f, line)) {
                    if (line.find("drm-driver:") == 0 && line.find("rocket") != string::npos) {
                        rocket = true;
                        cout << "rocket-client" << endl;
                    }
                    if (rocket && (line.find("drm-engine-") == 0 || line.find("drm-cycles-") == 0))
                        cout << line << endl;
                }
            }
        }
        cout << "profile " << calls << " " << prep << " " << device << " " << wait << " " << reduce
             << endl;
    }
    void start(Layer &l, ggml_tensor *t) {
        auto start = Clock::now();
        auto src = t->src[1];
        require(t->type == GGML_TYPE_F32 && t->src[0]->type == GGML_TYPE_Q4_K &&
                    src->type == GGML_TYPE_F32 && src->ne[0] == H && ggml_is_contiguous(src) &&
                    ggml_is_contiguous(t),
                "tile");
        for (int r = 0; r < 4; r++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)
                ->from_float((float *)src->data + r * H, x[r], H);
            for (int b = 0; b < B; b++)
                memcpy(a + r * H + b * 256, x[r][b].qs, 256);
        }
        memcpy(l.gpu->ptr[0], a, sizeof a);
        l.gpu->submit_work();
        if (ctx)
            pending = async(launch::async, [this, &l] {
                auto begin = Clock::now();
                int rc = g1w8_planes(ctx, a, raw, l.pack);
                device += ms(begin);
                return rc;
            });
        prep += ms(start);
        calls++;
    }
    Clock::time_point reduction;
    void finish(Layer &l) {
        auto t = Clock::now();
        l.gpu->finish_work();
        if (ctx)
            require(!pending.get(), "planes");
        else
            for (int g = 0; g < 48; g++)
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < N; j++) {
                        int v = 0;
                        for (int k = 0; k < 32; k++)
                            v += a[r * H + 32 * g + k] * l.matrix[j * H + 32 * g + k];
                        raw[(g * 4 + r) * N + j] = v;
                    }

        wait += ms(t);
        reduction = Clock::now();
    }
    void combine(Layer &l, float *out, int ith) {
        // Four contiguous output channels per vector, four real activation rows.
        for (int j = ith * (F / 4); j < (ith + 1) * (F / 4); j += 4) {
            int stride = j < N ? N : G;
            const int *base = j < N ? raw + j : (int *)l.gpu->ptr[2] + j - N;
            float32x4_t v[4]{};
            for (int b = 0; b < B; b++) {
                auto &s = l.scales[j / 4 * B + b];
                int32x4_t bias[4]{};
                for (int g = 0; g < 8; g += 2) {
                    auto sl = vld1q_s32(s.sc[g]), sh = vld1q_s32(s.sc[g + 1]);
                    auto ml = vld1q_s32(s.mn[g]), mh = vld1q_s32(s.mn[g + 1]);
                    for (int r = 0; r < 4; r++) {
                        auto &q = x[r][b];
                        int u = (b * 8 + g) * 4 + r;
                        auto dot = vmlaq_s32(vmulq_s32(vld1q_s32(base + u * stride), sl),
                                             vld1q_s32(base + (u + 4) * stride), sh);
                        v[r] =
                            vfmaq_f32(v[r], vcvtq_f32_s32(dot), vmulq_n_f32(vld1q_f32(s.d), q.d));
                        bias[r] = vmlaq_n_s32(bias[r], ml, q.bsums[2 * g] + q.bsums[2 * g + 1]);
                        bias[r] = vmlaq_n_s32(bias[r], mh, q.bsums[2 * g + 2] + q.bsums[2 * g + 3]);
                    }
                }
                for (int r = 0; r < 4; r++) {
                    auto correction =
                        vmulq_f32(vcvtq_f32_s32(bias[r]), vmulq_n_f32(vld1q_f32(s.m), x[r][b].d));
                    v[r] = vsubq_f32(v[r], correction);
                }
            }
            for (int r = 0; r < 4; r++)
                vst1q_f32(out + r * F + j, v[r]);
        }
    }
};
Head *active = nullptr;
int hook(ggml_tensor *t, int ith, int phase) {
    for (auto &l : active->layers)
        if (l.name == t->src[0]->name) {
            if (phase == 2)
                active->combine(l, (float *)t->data, ith);
            else if (!ith) {
                if (phase == 0)
                    active->start(l, t);
                if (phase == 1)
                    active->finish(l);
                if (phase == 3)
                    active->reduce += ms(active->reduction);
            }
            return 4;
        }
    return 0;
}
