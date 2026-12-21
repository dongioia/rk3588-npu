// SPDX-License-Identifier: AGPL-3.0-only
// Inkling 2 Mini CPU graph. See NOTICE for architecture and operator credits.
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifdef INKLING_ADAPTIVE
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <atomic>
#endif

#ifdef INKLING_MALI_GATE
#include <iostream>
#include "triad_spv.h"
#include <vulkan/vulkan.h>
#endif
#ifdef INKLING_PLACE
#include <iostream>
#include <vulkan/vulkan.h>
#include "triad_spv.h"
#endif
namespace {
using T = ggml_tensor *;
using Vec = std::vector<float>;
using Bank = std::vector<const Vec *>;
using Clock = std::chrono::steady_clock;
constexpr int H = 2304, KV = 1024, V = 200058, LIMIT = 2048;
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

struct Mapping {
    void *base;
    size_t size;
    explicit Mapping(const char *path) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "cannot open GGUF");
        struct stat st{};
        bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == 11663310784LL;
        size = st.st_size;
        base = ok ? mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        require(base != MAP_FAILED, "expected pinned Unsloth UD-IQ3_XXS");
    }
    ~Mapping() { munmap(base, size); }
};
struct Weights {
    Mapping file;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{nullptr, ggml_free};
    explicit Weights(const char *path) : file(path) {
        ggml_context *meta = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
            gguf_init_from_file(path, {true, &meta}), gguf_free);
        tensors.reset(meta);
        require(g && meta, "GGUF metadata");
        auto key = [&](const char *name, gguf_type ty) {
            auto i = gguf_find_key(g.get(), name);
            require(i >= 0 && gguf_get_kv_type(g.get(), i) == ty, "missing GGUF field");
            return i;
        };
        require(!strcmp(gguf_get_val_str(g.get(), key("general.architecture", GGUF_TYPE_STRING)),
                        "inkling2_loop"),
                "wrong architecture");
        for (auto [name, value] : std::initializer_list<std::pair<const char *, unsigned>>{
                 {"block_count", 24},
                 {"embedding_length", H},
                 {"loop.start", 6},
                 {"loop.end", 18},
                 {"loop.count", 3},
                 {"loop.gate_rank", 64},
                 {"expert_count", 128},
                 {"expert_used_count", 8},
                 {"attention.sliding_window", 1024},
                 {"vocab_size_unpadded", V},
                 {"shortconv.l_cache", 4}}) {
            auto k = std::string("inkling2_loop.") + name;
            require(gguf_get_val_u32(g.get(), key(k.c_str(), GGUF_TYPE_UINT32)) == value,
                    "unsupported geometry");
        }
        for (int i = 0; i < gguf_get_n_tensors(g.get()); i++) {
            auto t = get(gguf_get_tensor_name(g.get(), i));
            size_t off = gguf_get_data_offset(g.get()), rel = gguf_get_tensor_offset(g.get(), i);
            require(off <= file.size && rel <= file.size - off &&
                        ggml_nbytes(t) <= file.size - off - rel,
                    "GGUF bounds");
            t->data = static_cast<char *>(file.base) + off + rel;
        }
    }
    T get(const std::string &name) {
        auto t = ggml_get_tensor(tensors.get(), name.c_str());
        if (!t)
            throw std::runtime_error("missing " + name);
        return t;
    }
};

// Each visit owns its own history even when the physical block is reused.
struct History {
    std::vector<ggml_fp16_t> k, v;
    std::array<Vec, 4> taps;
    int base = 0;
    void advance(int position, bool local) {
        // Keep the entire batch's causal window in chronological order.
        int next = local ? std::max(0, position - 1023) / 128 * 128 : 0;
        if (next == base) return;
        require(next > base && next <= position, "window order");
        for (auto *buf : {&k, &v}) {
            require(buf->size() >= size_t(position-base)*KV, "short KV state");
            std::memmove(buf->data(), buf->data() + (next-base)*KV,
                         size_t(position-next)*KV*sizeof(ggml_fp16_t));
        }
        base = next;
    }
};
#ifdef INKLING_ADAPTIVE
#ifdef INKLING_PLACE
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
#include "integer_queue.inc"
#endif
#include "adaptive.inc"
#endif
#ifdef INKLING_MALI_GATE
#include "mali.inc"
#ifdef INKLING_PAIR
#include "value.inc"
#endif
#endif
struct Session {
#ifdef INKLING_MALI_GATE
    std::unique_ptr<MaliGate> gate;
    bool gpu=false;
#endif
#ifdef INKLING_ADAPTIVE
    std::unique_ptr<Adaptive> adaptive;
#endif
#ifdef INKLING_LANE_REPLAY
    Vec projection_rows;
    int substituted=0;
#endif
#ifdef INKLING_PAIR
    std::unique_ptr<PairKV> pair;
    bool use_pair=false;
#endif
    bool single_down=false;
    bool lean_decode=false;
    uint64_t avoided=0;
    Weights w;
    History state[48];
    std::unique_ptr<char[]> arena{new char[384u << 20]};
    int position = 0, threads;
    double times[4]{};
    bool poisoned = false;
    struct Pool {
        ggml_threadpool_t handle = nullptr;
        ~Pool() { if (handle) ggml_threadpool_free(handle); }
    } pools[9];
    ggml_threadpool_t pool(int workers) {
        auto &p = pools[workers].handle;
        if (!p) {
            auto params = ggml_threadpool_params_default(workers);
            p = ggml_threadpool_new(&params);
            require(p != nullptr, "thread pool");
        }
        return p;
    }
    std::vector<uint8_t> scratch;
    explicit Session(const char *path, int n) : w(path), threads(n) { ggml_cpu_init(); }
};
#ifdef INKLING_REPLAY
T replay_gate(ggml_context *, T, int);
#endif
#ifdef INKLING_BLOCK_TEST
struct Step;
T block_probe(Step &, T, T, T, bool);
#endif
#ifdef INKLING_HYBRID
struct Step;
T hybrid_gate(Step &, T, T, T, T);
#endif
struct Step {
#ifdef INKLING_BLOCK_TEST
    bool probe_first = false;
#endif
    Session &s;
    int n, pos, layer;
    std::string prefix;
    ggml_context *c;
    ggml_cgraph *graph;
    Step(Session &s, int n, int layer)
        : s(s), n(n), pos(s.position), layer(layer),
          prefix(layer < 0 ? "" : "blk." + std::to_string(layer) + "."),
          c(ggml_init({384u << 20, s.arena.get(), false})), graph(ggml_new_graph(c)) {}
    ~Step() { ggml_free(c); }
    T weight(std::string key) { return s.w.get(prefix + key + ".weight"); }
    T mm(const std::string &name, T x) {
#ifdef INKLING_LANE_REPLAY
        if(layer==0 && n==1 && pos>=128 && pos<224 && !s.projection_rows.empty() &&
           (name=="attn_gate" || name=="attn_k" || name=="attn_v")){
            int offset=name=="attn_gate"?0:name=="attn_k"?3072:4096;
            int width=offset?1024:3072;
            auto y=ggml_new_tensor_2d(c,GGML_TYPE_F32,width,1);
            require(s.projection_rows.size()==96*5120,"replay shape");
            memcpy(y->data,s.projection_rows.data()+(pos-128)*5120+offset,width*4);
            ++s.substituted;
            return y;
        }
#endif
        return ggml_mul_mat(c, weight(name), x);
    }
    T norm(T x, std::string name) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), weight(name)); }
    // A one-token step finishes synchronously. Input storage stays live
    // through result(), including x moved into the current depth bank.
    T alias(const Vec &v,int width,int height) {
        ggml_set_no_alloc(c,true);
        T t=ggml_new_tensor_2d(c,GGML_TYPE_F32,width,height);
        ggml_set_no_alloc(c,false);
        t->data=const_cast<float*>(v.data());
        return t;
    }
    T input(const Vec &a) {
        require(a.size() == size_t(n * H), "state shape");
        if(n==1 && s.lean_decode){
            s.avoided+=a.size()*4;
            return alias(a,H,n);
        }
        auto t = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, n);
        memcpy(t->data, a.data(), a.size() * 4);
        return t;
    }
    void execute(T result, int section) {
        ggml_build_forward_expand(graph, result);
        auto start = Clock::now();
        // Zero selects four big cores, adding the four little cores only for long MoE batches.
        int workers = s.threads ? s.threads : (section == 2 && n == 128 ? 8 : 4);
#ifdef INKLING_ADAPTIVE
        // Keep attention and the vocabulary head on the big cores.
        if (!s.threads && s.adaptive && section == 2 &&
            (n == 127 || (n == 1 && s.adaptive->wide_decode)))
            workers = 8;
#endif
        if(!s.threads && n==1 && section==2 && s.lean_decode)workers=7;
        if(!s.threads && n==1 && section==3 && s.lean_decode)workers=6;
        auto plan = ggml_graph_plan(graph, workers, s.pool(workers));
        if (s.scratch.size() < plan.work_size)
            s.scratch.resize(plan.work_size);
        plan.work_data = s.scratch.data();
        require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS,
                "GGML execution");
#ifdef INKLING_MALI_GATE
        #ifdef INKLING_PAIR
        if(s.use_pair && s.pair->error)std::rethrow_exception(s.pair->error);
#endif
        if(s.gpu && s.gate->failure)std::rethrow_exception(s.gate->failure);
#endif
#ifdef INKLING_PLACE
        if(s.adaptive && s.adaptive->placement){
            auto &a=*s.adaptive;
            auto &p=*a.placement;
            if(p.error)std::rethrow_exception(p.error);
            // All workers finished. Publish a fully initialized bank only now.
            if(section==2 && p.stage>=0){
                p.key[p.bank]=a.work[p.stage].id;
                ++p.loads;
                p.stage=-1;
            }
        }
#endif
        s.times[section] += std::chrono::duration<double>(Clock::now() - start).count();
        ggml_graph_clear(graph);
    }
    T mix(const Bank &bank, T x, const std::string &name) {
        auto reshape = [&](T v) { return ggml_rms_norm(c, ggml_reshape_3d(c, v, H, 1, n), 1e-6f); };
        auto states = reshape(x);
        for (auto a : bank)
            states = ggml_concat(c, reshape(input(*a)), states, 1);
        auto q = weight(name);
        if (n > 1)
            q = ggml_repeat_4d(c, q, H, q->ne[1], n, 1);
        auto probs = ggml_soft_max_ext(c, ggml_mul_mat(c, states, q), nullptr, 1.f / sqrtf(H), 0);
        return ggml_mul_mat(c, probs, ggml_cont(c, ggml_transpose(c, states)));
    }
    T row(T x, int index) {
        auto r = ggml_view_3d(c, x, 1, H, n, x->nb[1], x->nb[2], index * x->nb[0]);
        return ggml_reshape_2d(c, ggml_cont(c, r), H, n);
    }
    T control(T x, T msgs, int index) {
        if (!msgs)
            return x;
        std::string key = std::string("loop_") +
                          std::array<const char *, 4>{"q", "k", "v", "ffn"}[index] + "_ctrl_";
        auto msg = row(msgs, index);
        auto joined = ggml_concat(c, ggml_rms_norm(c, x, 1e-6f), ggml_rms_norm(c, msg, 1e-6f), 0);
        auto gate = mm(key + "down", joined);
        auto keep = ggml_sub(c, x, ggml_mul(c, ggml_tanh(c, mm(key + "forget", gate)), x));
        return ggml_add(c, keep, ggml_mul(c, ggml_tanh(c, mm(key + "gain", gate)), msg));
    }
    T conv(T x, const std::string &name, Vec &past, T taps = nullptr) {
        int width = x->ne[0];
        past.resize(3 * width);
        // The concat materializes the complete window before the history
        // update. Only this copy destination may modify the aliased buffer.
        bool direct=n==1 && s.lean_decode;
        auto old=direct ? alias(past,3,width) : ggml_new_tensor_2d(c,GGML_TYPE_F32,3,width);
        if(!direct)memcpy(old->data,past.data(),past.size()*4);
        else s.avoided+=past.size()*8;
        auto all = ggml_concat(c, old, ggml_transpose(c, x), 0);
        auto last = ggml_view_2d(c, all, 3, width, all->nb[1], n * 4);
        ggml_build_forward_expand(graph, ggml_cpy(c, last, old));
        if(!direct)saved.push_back({&past, old});
        auto y = ggml_reshape_2d(c, ggml_ssm_conv(c, all, weight(name)), width, n);
        if (taps) {
            for (int j = 0; j < 4; ++j) {
                auto factor = ggml_view_3d(c, taps, 1, 8, n, 16, 128, j * 4);
                auto v = ggml_view_2d(c, all, n, width, all->nb[1], (3 - j) * 4);
                auto group = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, v)), 128, 8, n);
                y = ggml_add(c, y, ggml_reshape_2d(c, ggml_mul(c, group, factor), width, n));
            }
        }
        return ggml_scale(c, ggml_add(c, x, y), 1.f / sqrtf(taps ? 9.f : 5.f));
    }
    std::vector<std::pair<Vec *, T>> saved;
    T cached(T x, std::vector<ggml_fp16_t> &mem, int len, int offset) {
        if (mem.size() < size_t(len) * KV) {
            // Avoid vector doubling from 1,024 to 2,048 on sliding layers.
            mem.reserve(size_t(len) * KV);
            mem.resize(size_t(len) * KV);
        }
        ggml_set_no_alloc(c, true);
        auto full = ggml_new_tensor_3d(c, GGML_TYPE_F16, 128, 8, len);
        ggml_set_no_alloc(c, false);
        full->data = mem.data();
        auto dst = ggml_view_3d(c, full, 128, 8, n, 256, KV * 2, offset * KV * 2);
        ggml_build_forward_expand(graph, ggml_cpy(c, x, dst));
        return ggml_permute(c, full, 0, 2, 1, 3);
    }
    T attention(T x, const Bank &bank, T msgs, History &h) {
        bool local = layer % 6 != 5;
        auto m = layer ? mix(bank, x, "attn_res_query") : nullptr;
        T in[3];
        for (int i = 0; i < 3; i++) {
            if (local && i && !msgs) {
                in[i] = in[0];
                continue;
            }
            auto a = m ? row(m, local ? 0 : i) : x;
            auto key = local ? "attn_norm"
                             : std::array<const char *, 3>{"attn_q_inp_norm", "attn_k_inp_norm",
                                                           "attn_v_inp_norm"}[i];
            in[i] = norm(control(a, msgs, i), key);
        }
#ifdef INKLING_MALI_GATE
        MaliGate *device=nullptr;
        if(s.gpu && n==1 && s.gate->index[layer]){
            device=s.gate.get();
            device->bank=device->index[layer]-1;
            require(device && ggml_is_contiguous(in[0]) && ggml_nelements(in[0])==H &&
                    in[0]->type==GGML_TYPE_F32,"gate activation");
            in[0]=ggml_map_custom1_inplace(c,in[0],MaliGate::launch,1,device);
        }
#endif
        auto clip = [&](T t, int dim, int heads, float cap, const char *gain) {
            auto a = ggml_reshape_3d(c, t, dim, heads, n);
            if (gain)
                a = ggml_mul(c, a, weight(gain));
            return ggml_scale(c, ggml_l2_norm(c, a, cap), cap);
        };
#ifdef INKLING_PAIR
        T pair=nullptr;
        if(layer==0 && n==1 && s.use_pair){
            require(device && s.pair && !msgs && s.threads==4,"KV dispatch");
            auto buf=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,1);
            pair=ggml_map_custom2_inplace(c,buf,in[0],PairKV::run,4,s.pair.get());
        }
#endif
        auto kv = [&](int i, std::string k) {
#ifdef INKLING_PAIR
            if(pair){
                auto y=ggml_view_2d(c,pair,1024,1,4096,(i-1)*4096);
                return conv(y,k+"_conv",h.taps[i-1],nullptr);
            }
#endif
            return conv(mm(k, in[i]), k + "_conv", h.taps[i - 1],
                        local ? nullptr : mm(k + "_conv_proj", in[i]));
        };
        auto q = clip(mm("attn_q", in[0]), 128, 24, sqrtf(512), "attn_q_clip");
        auto k = clip(kv(1, "attn_k"), 128, 8, sqrtf(512), nullptr);
        auto v = ggml_rms_norm(c, ggml_reshape_3d(c, kv(2, "attn_v"), 128, 8, n), 1e-6f);
        auto r = clip(mm("attn_rel", in[0]), 16, 24, 8, "attn_rel_clip");
        // Before token 257 only the first 256 relative distances can be visible.
        auto table = weight("attn_rel_bias");
#ifdef INKLING_CALIBRATE
        // Keep the full-table calibration baseline reproducible.
        const int bins = 1024;
#else
        const int bins = n==1 && s.lean_decode && pos<256
            ? ((pos+16)/16)*16 : (pos+n<=256?256:1024);
#endif
        if (bins < 1024)
            table = ggml_view_2d(c, table, 16, bins, table->nb[1], 0);
        auto bias = ggml_mul_mat(c, ggml_pad(c, table, 0, 1, 0, 0), r);
        bias = ggml_sub(c, bias, ggml_reshape_3d(c, mm("attn_sink_proj", in[0]), 1, 24, n));
        h.advance(pos, local);
        const int offset = pos - h.base;
        int len = (offset + n + 255) / 256 * 256;
        // Preserve the pinned split-KV partition for lengths >=512.
        if(n==1 && s.lean_decode && len==256)len=offset+n;
        require(!local || len <= 1280, "window overflow");
        auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, len, n);
        auto dist = ggml_new_tensor_2d(c, GGML_TYPE_I32, len, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < len; ++j) {
                int d = offset + i - j;
                static_cast<int *>(dist->data)[i * len + j] = d >= 0 && d < bins ? d : bins;
                static_cast<ggml_fp16_t *>(mask->data)[i * len + j] =
                    (d < 0 || (local && d >= 1024)) ? 0xfc00 : 0;
            }
        auto z = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), cached(k, h.k, len, offset),
                                     cached(v, h.v, len, offset), mask, 1.f / sqrtf(128), 0, 0);
        ggml_flash_attn_ext_set_bias(z, bias, dist);
        ggml_flash_attn_ext_set_sinks(z, ggml_fill(c, ggml_new_tensor_1d(c, GGML_TYPE_F32, 24), 0));
        ggml_prec_set_acc(z, GGML_PREC_F32);
        T gate;
#ifdef INKLING_MALI_GATE
        if(device)gate=ggml_map_custom2_inplace(c,ggml_new_tensor_2d(c,GGML_TYPE_F32,3072,1),
                                              z,MaliGate::collect,1,device);
        else
#endif
        gate=mm("attn_gate",in[0]);
        auto a=ggml_mul(c,ggml_reshape_2d(c,z,3072,n),ggml_sigmoid(c,gate));
        return conv(mm("attn_output", a), "attn_post_conv", h.taps[2]);
    }
#ifdef INKLING_CALIBRATE
    T selected{}, normalized{}, activated{}, gate_up{}, down{};
#endif
    T moe(T x) {
        auto p = ggml_sigmoid(c, mm("ffn_gate_inp", x));
        auto ids = ggml_argsort_top_k(c, ggml_add(c, p, s.w.get(prefix + "exp_probs_b.bias")), 8);
        auto probs =
            ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, p, 1, 128, n), ids), 8, n);
        auto sum = ggml_clamp(c, ggml_sum_rows(c, probs), 0x1p-14f, INFINITY);
        auto weights = ggml_scale(c, ggml_reshape_3d(c, ggml_div(c, probs, sum), 1, 8, n), 8);
        auto expert = [&](const std::string &key, T data) {
            auto scale = ggml_get_tensor(s.w.tensors.get(), (prefix + key + ".scale").c_str());
#ifdef INKLING_ADAPTIVE
#ifdef INKLING_TOKEN
            if (s.adaptive && n==1 && s.threads==4 && key=="ffn_gate_up_exps")
                if (auto t=s.adaptive->one.apply(c,weight(key),data,ids,scale)) return t;
#endif
            if (s.adaptive && s.adaptive->use_down && (n >= 127 || (s.single_down && n==1)) && key == "ffn_down_exps" &&
                weight(key)->type == GGML_TYPE_NVFP4)
                return s.adaptive->down.apply(c,weight(key),data,ids,scale);
            if (s.adaptive && n >= 127 && key == "ffn_gate_up_exps" && weight(key)->type == GGML_TYPE_IQ3_XXS)
                return s.adaptive->gate(c, layer, weight(key), data, ids, scale);
#endif
#ifdef INKLING_HYBRID
            if (n == 128 && key == "ffn_gate_up_exps" && weight(key)->type == GGML_TYPE_IQ3_XXS)
                return hybrid_gate(*this, weight(key), data, ids, scale);
#endif
            return ggml_mul_mat_id_ext(c, weight(key), data, ids, scale, nullptr);
        };
        auto cap = [&](T a, float t) {
            return ggml_scale(c, ggml_tanh(c, ggml_scale(c, a, 1.f / t)), t);
        };
        auto gu = expert("ffn_gate_up_exps", ggml_reshape_3d(c, x, H, 1, n));
#ifdef INKLING_BLOCK_TEST
        if (probe_first) gu = block_probe(*this, gu, ids, x, false);
#endif
#ifdef INKLING_REPLAY
        gu = replay_gate(c, gu, layer);
#endif
        auto half = [&](int i) {
            return ggml_view_3d(c, gu, 1152, 8, n, gu->nb[1], gu->nb[2], i * 1152 * 4);
        };
        auto gate = half(0);
        auto hidden =
            ggml_mul(c, ggml_mul(c, cap(gate, 4), ggml_sigmoid(c, gate)), cap(half(1), 25));
        auto projected = expert("ffn_down_exps", hidden);
#ifdef INKLING_BLOCK_TEST
        if (probe_first) projected = block_probe(*this, projected, ids, hidden, true);
#endif
#ifdef INKLING_CALIBRATE
        selected = ids;
        normalized = x;
        activated = hidden;
        gate_up = gu;
        down = projected;
#endif
        auto values = ggml_mul(c, projected, weights);
        T out = nullptr;
        for (int j = 0; j < 8; ++j) {
            auto part = ggml_view_2d(c, values, H, n, values->nb[2], j * values->nb[1]);
            out = j ? ggml_add(c, out, part) : part;
        }
        return out;
    }
    Vec result(T x, int phase) {
        execute(x, phase);
        for (auto [past, old] : saved)
            memcpy(past->data(), old->data, past->size() * 4);
        require(ggml_is_contiguous(x) && x->type == GGML_TYPE_F32, "result layout");
        auto ptr = static_cast<float *>(x->data);
        return Vec(ptr, ptr + ggml_nelements(x));
    }
};

#ifdef INKLING_CALIBRATE
void collect(Step &, int);
#endif
using Trace = void (*)(int, const float *, int);
void forward(Session &s, const int *tokens, int n, const unsigned char *plan, float *out,
             Trace trace) {
    require(n > 0 && n <= 128 && s.position + n <= LIMIT, "context");
    for (int i = 0; i < n; ++i)
        require(tokens[i] >= 0 && tokens[i] < V, "token");
    Vec x;
    {
        Step a(s, n, -1);
        auto ids = ggml_new_tensor_1d(a.c, GGML_TYPE_I32, n);
        memcpy(ids->data, tokens, n * 4);
        x = a.result(a.norm(ggml_get_rows(a.c, a.weight("token_embd"), ids), "token_embd_norm"), 0);
    }
    std::array<Vec, 48> stored;
    Bank blocks, previous;
    Vec prelude, carry;
    for (int visit = 0; visit < 48; visit++) {
        int p = plan[2 * visit], slot = plan[2 * visit + 1];
        require(p < 24 && slot < 48, "invalid visit");
        if (visit == 6)
            prelude = x;
        if (visit == 18 || visit == 30) {
            require(blocks.size() == 3, "invalid depth");
            previous = {blocks.back()};
            carry = std::move(x);
            x = prelude;
            blocks.resize(1);
        }
        if (visit == 42)
            previous.clear();
        auto &hist = s.state[slot];
        Vec messages;
        {
            Step a(s, n, p);
            auto input = a.input(x);
            T msg = previous.empty() ? nullptr : a.mix(previous, a.input(carry), "loop_msg_query");
            auto y = a.attention(input, blocks, msg, hist);
            if (p % 6)
                y = ggml_add(a.c, input, y);
            else {
                stored[visit] = std::move(x);
                blocks.push_back(&stored[visit]);
            }
            x = a.result(y, 1);
            if (msg) {
                auto f = static_cast<float *>(msg->data);
                require(f != nullptr, "loop message data");
                messages = Vec(f, f + 4 * H * n);
            }
        }
        {
            Step F(s, n, p);
#ifdef INKLING_BLOCK_TEST
            F.probe_first = visit == 11 && s.position == 0 && n == 128;
#endif
            auto skip = F.input(x);
            auto depth = F.mix(blocks, skip, "ffn_res_query");
            auto a = ggml_reshape_2d(F.c, depth, H, n);
            if (!messages.empty()) {
                auto msg = ggml_new_tensor_3d(F.c, GGML_TYPE_F32, 4, H, n);
                memcpy(msg->data, messages.data(), messages.size() * 4);
                a = F.control(a, msg, 3);
            }
            auto y = F.moe(F.norm(a, "ffn_norm"));
            y = F.conv(y, "ffn_post_conv", hist.taps[3]);
            x = F.result(ggml_add(F.c, skip, y), 2);
#ifdef INKLING_CALIBRATE
            collect(F,slot);
#endif
        }
        if (trace)
            trace(slot, x.data(), n * H);
    }
    Step a(s, n, -1);
    auto h = a.mix(blocks, a.input(x), "output_res_query");
    auto y = a.norm(ggml_reshape_2d(a.c, h, H, n), "output_norm");
    y = a.mm("output", ggml_view_1d(a.c, y, H, (n - 1) * y->nb[1]));
    y = ggml_scale(a.c, ggml_tanh(a.c, ggml_scale(a.c, y, 1.f / 30)), 30);
    a.execute(y, 3);
    memcpy(out, y->data, V * 4);
    s.position += n;
}
} // namespace
extern "C" void *ink_open(const char *file, int threads) {
    try {
        require(threads >= 0 && threads <= 8, "threads");
        return new Session(file, threads);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return nullptr;
    }
}
#ifdef INKLING_ADAPTIVE
#ifdef INKLING_PLACE
extern "C" int ink_placement(Session *s,bool enabled){
    if(s->threads!=4 || !s->adaptive || s->position || s->poisoned)return -1;
    auto &p=s->adaptive->placement;
    if(p && p->error)return -1;
    try{
        if(enabled && !p)p=std::make_unique<Adaptive::Placement>();
        if(p)p->enabled=enabled;
        return 0;
    }catch(...){return -1;}
}
extern "C" void ink_counts(Session *s,uint64_t *v){
    if(!s->adaptive || !s->adaptive->placement)return;
    const auto &p=*s->adaptive->placement;
    v[0]=p.visits;v[1]=p.loads;v[2]=p.dispatches;v[3]=p.routed;v[4]=p.blocked;
}
#endif
#ifdef INKLING_TOKEN
extern "C" int ink_token(Session *s,int mode){
    if(mode<0 || mode>3 || s->threads!=4 || !s->adaptive || s->position || s->poisoned)
        return -1;
    s->adaptive->one.enabled=(mode&1)!=0;
    s->adaptive->down.fast=(mode&2)!=0;
    return 0;
}
#endif
extern "C" int ink_cache(Session *s,size_t mib) {
    if(mib>512 || s->position || s->poisoned)return -1;
    s->adaptive.reset();
    s->single_down=false;
    s->lean_decode=false;
    try {
        if(mib)s->adaptive=std::make_unique<Adaptive>(mib<<20);
        s->single_down=bool(mib) && s->threads==4;
        s->lean_decode=bool(mib) && (!s->threads || s->threads==4);
        return 0;
    } catch(const std::bad_alloc &){return -1;}
}
#endif
extern "C" void ink_close(Session *s) { delete s; }
extern "C" void ink_reset(Session *s) {
    for (auto &h : s->state)
        h = History{};
    s->position = 0;
    s->poisoned = false;
}
extern "C" int ink_run(Session *s, const int *ids, int n, const unsigned char *plan, float *out,
                       Trace trace, double *times) {
    try {
        require(!s->poisoned, "reset required");
        std::fill_n(s->times, 4, 0.);
        forward(*s, ids, n, plan, out, trace);
        std::copy_n(s->times, 4, times);
        return 0;
    } catch (const std::exception &e) {
        s->poisoned = true;
        fprintf(stderr, "%s\n", e.what());
        return -1;
    }
}
