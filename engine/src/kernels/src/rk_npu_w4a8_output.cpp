#include "rk_npu_half_bits.h"
#include "rk_npu_w4a8_cpu.h"
#include "rk_npu_trace.h"
#include <stdexcept>
#include <cstring>
#include "../../../extra/final.hpp"
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__aarch64__)
#include "rk_npu_w4a8_reduce_neon.h"
#include <arm_neon.h>
#endif

namespace rknpu2_matmul_open::detail {
namespace {
#if defined(__aarch64__)
template <bool Half> inline void store_output4(float32x4_t y, void *output, size_t offset) {
    if constexpr (!Half) {
        vst1q_f32(static_cast<float *>(output) + offset, y);
    } else {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        vst1_u16(static_cast<uint16_t *>(output) + offset, vreinterpret_u16_f16(vcvt_f16_f32(y)));
#else
        float values[4];
        vst1q_f32(values, y);
        for (int j = 0; j < 4; ++j)
            static_cast<uint16_t *>(output)[offset + j] = rknpu2_matmul_open::bits::float_to_half(values[j]);
#endif
    }
}
#endif

// One N8 group / token. Two adjacent INT16 rows become one INT32 row.
// The native accumulator has exactly the same byte footprint as the partial.
template <bool First, bool Final, bool Half>
inline void combine8(const W4A8Reduction &state, const I4Tile &t, int N, const int16_t *partial,
                     int32_t *acc, int nb, int r) {
    const int logical_m = t.m / 2;
    const size_t index = (size_t(nb / 8) * logical_m + r) * 8;
    const auto *high = partial + index * 2;
    const auto *low = high + 8;
    auto *destination = acc + index;
    const auto *initial = First ? state.correction + t.n0 + nb : destination;
    const int m = t.m0 / 2 + r, n = t.n0 + nb;
    const int count = std::min(8, t.logical_n - nb);
#if defined(__aarch64__)
    if (count == 8) {
        const auto h = vld1q_s16(high), l = vld1q_s16(low);
        auto v0 = vmlal_n_s16(vld1q_s32(initial), vget_low_s16(h), 16);
        auto v1 = vmlal_n_s16(vld1q_s32(initial + 4), vget_high_s16(h), 16);
        v0 = vaddw_s16(v0, vget_low_s16(l));
        v1 = vaddw_s16(v1, vget_high_s16(l));
        if constexpr (Final) {
            const auto as = vdupq_n_f32(state.a_scale[m]);
            const auto y0 =
                vmulq_f32(vmulq_f32(vcvtq_f32_s32(v0), as), vld1q_f32(state.w_scale + n));
            const auto y1 =
                vmulq_f32(vmulq_f32(vcvtq_f32_s32(v1), as), vld1q_f32(state.w_scale + n + 4));
            store_output4<Half>(y0, state.output, size_t(m) * N + n);
            store_output4<Half>(y1, state.output, size_t(m) * N + n + 4);
        } else {
            vst1q_s32(destination, v0);
            vst1q_s32(destination + 4, v1);
        }
        return;
    }
#endif
    for (int j = 0; j < count; ++j) {
        const int32_t v = int32_t(int64_t(initial[j]) + 16 * int64_t(high[j]) + low[j]);
        if constexpr (Final) {
            const float y = (float(v) * state.a_scale[m]) * state.w_scale[n + j];
            if constexpr (Half)
                static_cast<uint16_t *>(state.output)[size_t(m) * N + n + j] =
                    rknpu2_matmul_open::bits::float_to_half(y);
            else
                static_cast<float *>(state.output)[size_t(m) * N + n + j] = y;
        } else {
            destination[j] = v;
        }
    }
}

template <bool First, bool Final, bool Half>
void reduce_tile(const W4A8Reduction &state, const rk_npu_i4_config &cfg, const I4Tile &t,
                 const int16_t *partial, int nbegin, int nend) {
    const int rows = t.m / 2;
    auto *acc = state.accumulator + t.output_offset / 4;
    if constexpr (!Final) {
        // Contiguous reads and writes across all tokens of each N8 block.
        int nb = nbegin;
#if defined(__aarch64__)
        const int full_end = std::min(nend, t.logical_n / 8 * 8);
        if (nb < full_end) {
            const size_t index = size_t(nb / 8) * rows * 8;
            w4reduce::accumulate<First>(partial + index * 2, acc + index,
                                        state.correction + t.n0 + nb, rows, (full_end - nb) / 8);
            nb = full_end;
        }
#endif
        for (; nb < std::min(nend, t.logical_n); nb += 8)
            for (int r = 0; r < t.m / 2; ++r)
                combine8<First, false, Half>(state, t, cfg.N, partial, acc, nb, r);
    } else {
        // Transpose only once, completing at least one FP16 cache line
        // per row before moving on. Interleaving small stores across
        // row strides such as N=4096 otherwise thrashes the same L1 sets.
        int n0 = nbegin;
#if defined(__aarch64__)
        for (; n0 + 32 <= std::min(nend, t.logical_n); n0 += 32) {
            const size_t index = size_t(n0 / 8) * rows * 8;
            const int m = t.m0 / 2, n = t.n0 + n0;
            w4reduce::finish32<First, Half>(partial + index * 2, acc + index, state.correction + n,
                                            state.a_scale + m, state.w_scale + n, state.output,
                                            size_t(m) * cfg.N + n, cfg.N, rows);
        }
#endif
        for (; n0 < std::min(nend, t.logical_n); n0 += 32)
            for (int r = 0; r < t.m / 2; ++r)
                for (int nb = n0; nb < std::min(n0 + 32, t.logical_n); nb += 8)
                    combine8<First, true, Half>(state, t, cfg.N, partial, acc, nb, r);
    }
}

template <bool First, bool Final, bool Half>
void reduce_tiles(const W4A8Reduction &state, const rk_npu_i4_config &cfg,
                  const std::vector<I4Tile> &tiles, const int16_t *src, const std::vector<const int16_t*>* ptrs=nullptr) {
    const int threads = cfg.cpu_threads;
    const bool parallel = threads > 1 && int64_t(cfg.M / 2) * cfg.N >= 65536;
    if constexpr (!Final) {
        // Preserve native streaming ownership between intermediate waves.
#pragma omp parallel for num_threads(threads) schedule(static) if (parallel)
        for (int i = 0; i < int(tiles.size()); ++i)
            reduce_tile<First, false, Half>(state, cfg, tiles[i], src+tiles[i].output_offset/2, 0, tiles[i].logical_n);
    } else {
        int64_t jobs = 0;
        for (const auto &t : tiles)
            jobs += int64_t((t.logical_n + 31) / 32) * (t.m / 2);
#pragma omp parallel num_threads(threads) if (parallel)
        {
            int id = 0, workers = 1;
#ifdef _OPENMP
            id = omp_get_thread_num();
            workers = omp_get_num_threads();
#endif
            const int64_t begin = jobs * id / workers, end = jobs * (id + 1) / workers;
            int64_t offset = 0;
            for (const auto &t : tiles) {
                const int rows = t.m / 2;
                const int64_t work = int64_t((t.logical_n + 31) / 32) * rows;
                const int nbegin =
                    int((std::clamp(begin - offset, int64_t(0), work) + rows - 1) / rows) * 32;
                const int nend =
                    int((std::clamp(end - offset, int64_t(0), work) + rows - 1) / rows) * 32;
                offset += work;
                if (nbegin < nend)
                    reduce_tile<First, true, Half>(state, cfg, t, ptrs ? (*ptrs)[&t-tiles.data()] : src+t.output_offset/2, nbegin, nend);
            }
        }
    }
}
} // namespace

// Merge two native high/low wave pairs while the four N8 groups fit in L1.
int r05_merge_waves(const W4A8Reduction& state,const rk_npu_i4_config& cfg,
                    const std::vector<I4Tile>& tiles,const r05last::Spans& first,
                    const r05last::Spans& last) {
    std::vector<const int16_t*> previous, second;
    for(const auto& t:tiles){
        if(t.logical_n%32 || t.logical_n!=t.n || t.m%2 || t.m>256)
            return RK_NPU_ERR_PARAM;
        previous.push_back(r05last::tile(first,t.output_offset/2,size_t(t.m)*t.n));
        second.push_back(r05last::tile(last,t.output_offset/2,size_t(t.m)*t.n));
    }
#pragma omp parallel for num_threads(cfg.cpu_threads) schedule(static)
    for(size_t i=0;i<tiles.size();++i){
        const auto& t=tiles[i];
        const int rows=t.m/2;
        alignas(64) int32_t scratch[128*32];
        for(int col=0;col<t.logical_n;col+=32){
            const auto idx=size_t(col/8)*rows*16;
            const auto* correction=state.correction+t.n0+col;
            w4reduce::accumulate<true>(previous[i]+idx,scratch,correction,rows,4);
            const auto* p=second[i]+idx;
            const auto* a=state.a_scale+t.m0/2;
            const auto* w=state.w_scale+t.n0+col;
            const size_t out=size_t(t.m0/2)*cfg.N+t.n0+col;
            if(state.half) w4reduce::finish32<false,true>(p,scratch,correction,a,w,state.output,out,cfg.N,rows);
            else w4reduce::finish32<false,false>(p,scratch,correction,a,w,state.output,out,cfg.N,rows);
        }
    }
    return RK_NPU_OK;
}

// Merge all retired waves of one native projection in a private N32 accumulator.
int r05_merge_all(const W4A8Reduction& state,const rk_npu_i4_config& cfg,
                  const std::vector<I4Tile>& tiles,const std::vector<const r05last::Spans*>& waves){
    const size_t count=waves.size();
    if(count<3 || count>6)return RK_NPU_ERR_PARAM;
    std::vector<const int16_t*> input(tiles.size()*count);
    for(size_t i=0;i<tiles.size();++i){
        const auto& t=tiles[i];
        if(t.logical_n%32 || t.logical_n!=t.n || t.m%2 || t.m>256)return RK_NPU_ERR_PARAM;
        for(size_t w=0;w<count;++w)
            input[i*count+w]=r05last::tile(*waves[w],t.output_offset/2,size_t(t.m)*t.n);
    }
#pragma omp parallel for num_threads(cfg.cpu_threads) schedule(static)
    for(size_t i=0;i<tiles.size();++i){
        const auto& t=tiles[i];
        const int rows=t.m/2;
        alignas(64) int32_t scratch[128*32];
        for(int col=0;col<t.logical_n;col+=32){
            const auto idx=size_t(col/8)*rows*16;
            const auto* correction=state.correction+t.n0+col;
            w4reduce::accumulate<true>(input[i*count]+idx,scratch,correction,rows,4);
            for(size_t wave=1;wave+1<count;++wave)
                w4reduce::accumulate<false>(input[i*count+wave]+idx,scratch,correction,rows,4);
            const auto* p=input[(i+1)*count-1]+idx;
            const auto* a=state.a_scale+t.m0/2;
            const auto* w=state.w_scale+t.n0+col;
            const size_t out=size_t(t.m0/2)*cfg.N+t.n0+col;
            if(state.half) w4reduce::finish32<false,true>(p,scratch,correction,a,w,state.output,out,cfg.N,rows);
            else w4reduce::finish32<false,false>(p,scratch,correction,a,w,state.output,out,cfg.N,rows);
        }
    }
    return RK_NPU_OK;
}
int r05_consume_pair(void* opaque,const I4Plan& plan,const int16_t* first,const int16_t* second){
    struct Work{W4A8Reduction& state;const I4Plan& plan;const int16_t* a;const int16_t* b; const r05last::Spans* previous;};
    Work w{*static_cast<W4A8Reduction*>(opaque),plan,first,second,nullptr};
    return r05last::read_first(first,[](void* arg,const r05last::Spans& previous,bool){
        auto& work=*static_cast<Work*>(arg);
        work.previous=&previous;
        return r05last::read(work.b,[](void* arg,const r05last::Spans& spans,bool check){
        auto& w=*static_cast<Work*>(arg);
        const auto& cfg=w.plan.config();
        auto rc=r05_merge_waves(w.state,cfg,w.plan.tiles(),*w.previous,spans);
        if(!rc && check){
            const size_t bytes=size_t(cfg.M/2)*cfg.N*(w.state.half?2:4);
            std::vector<uint32_t> oracle((bytes+3)/4);
            auto ref=w.state;ref.output=oracle.data();
            reduce_tiles<true,false,false>(ref,cfg,w.plan.tiles(),w.a);
            if(ref.half)reduce_tiles<false,true,true>(ref,cfg,w.plan.tiles(),w.b);
            else reduce_tiles<false,true,false>(ref,cfg,w.plan.tiles(),w.b);
            if(std::memcmp(w.state.output,oracle.data(),bytes))throw std::runtime_error("two-wave output differs");
        }
        return rc;
        },&work);
    },&w);
}

std::vector<W4A8SwiGLUPair> w4a8_swiglu_pairs(int N, const std::vector<I4Tile> &tiles) {
    if (N <= 0 || N % 64) throw std::invalid_argument("SwiGLU requires N%64=0");
    const int F = N / 2;
    std::vector<W4A8SwiGLUPair> pairs;
    for (const auto &g : tiles) {
        for (int n = g.n0; n < std::min(F, g.n0 + g.logical_n); n += 32) {
            const I4Tile *up = nullptr;
            for (const auto &u : tiles)
                if (u.m0 == g.m0 && u.m == g.m && u.n0 <= n + F && n + F + 32 <= u.n0 + u.logical_n) {
                    up = &u;
                    break;
                }
            if (!up) throw std::invalid_argument("SwiGLU gate/up tile mismatch");
            const int rows = g.m / 2;
            const uint64_t go = uint64_t((n - g.n0) / 8) * rows * 16;
            const uint64_t uo = uint64_t((n + F - up->n0) / 8) * rows * 16;
            pairs.push_back({g.output_offset / 2 + go, up->output_offset / 2 + uo,
                             g.output_offset / 4 + go / 2, up->output_offset / 4 + uo / 2,
                             g.m0 / 2, rows, n});
        }
    }
    return pairs;
}

int w4a8_reduce_tiles(const W4A8Reduction &state, const rk_npu_i4_config &cfg,
                      const std::vector<I4Tile> &tiles, int wave, int waves, const int16_t *src) {
    if (!src || !state.accumulator || !state.correction || !state.a_scale || !state.w_scale ||
        !state.output || wave < 0 || wave >= waves || cfg.cpu_threads < 1 || cfg.cpu_threads > 4)
        return RK_NPU_ERR_PARAM;
    for (const auto &t : tiles)
        if (t.m0 % 2 || t.m <= 0 || t.m % 2)
            return RK_NPU_ERR_PARAM;
    if(waves>2 && !state.swiglu_pairs && r05last::active()){
        // Only the calling thread enters consume. Its worker may submit the next
        // wave while we record the host binding. All views are opened after wait.
        static thread_local std::vector<const int16_t*> hosts;
        if(!wave) hosts.clear();
        if(hosts.size()!=size_t(wave))return RK_NPU_ERR_PARAM;
        hosts.push_back(src);
        if(wave+1<waves){
            if(!r05last::check_all())return RK_NPU_OK;
        }else{
            struct Work {const W4A8Reduction& state;const rk_npu_i4_config& cfg;
                         const std::vector<I4Tile>& tiles;const int16_t* last;} work{state,cfg,tiles,src};
            return r05last::read_all(hosts,[](void* arg,const std::vector<const r05last::Spans*>& spans,bool check){
                auto& w=*static_cast<Work*>(arg);
                int rc=r05_merge_all(w.state,w.cfg,w.tiles,spans);
                if(!rc && check){
                    const size_t bytes=size_t(w.cfg.M/2)*w.cfg.N*(w.state.half?2:4);
                    std::vector<uint32_t> oracle((bytes+3)/4);
                    auto ref=w.state;ref.output=oracle.data();
                    if(ref.half)reduce_tiles<false,true,true>(ref,w.cfg,w.tiles,w.last);
                    else reduce_tiles<false,true,false>(ref,w.cfg,w.tiles,w.last);
                    if(std::memcmp(w.state.output,oracle.data(),bytes))throw std::runtime_error("multi-wave oracle");
                }
                return rc;
            },&work);
        }
    }
    if (wave + 1 == waves) {
        if(!state.swiglu_pairs && r05last::active()){
            struct Work {const W4A8Reduction& state;const rk_npu_i4_config& cfg;const std::vector<I4Tile>& tiles;const int16_t* flat;};
            Work w{state,cfg,tiles,src};
            return r05last::read(src,[](void* arg,const r05last::Spans& spans,bool check){
                auto& w=*static_cast<Work*>(arg);
                std::vector<const int16_t*> ptrs;
                ptrs.reserve(w.tiles.size());
                for(const auto& t:w.tiles)
                    ptrs.push_back(r05last::tile(spans,t.output_offset/2,size_t(t.m)*t.n));
                size_t bytes=size_t(w.cfg.M/2)*w.cfg.N*(w.state.half?2:4);
                auto finish=[&](const W4A8Reduction& state,const std::vector<const int16_t*>* p){
                    if(state.half)reduce_tiles<false,true,true>(state,w.cfg,w.tiles,w.flat,p);
                    else reduce_tiles<false,true,false>(state,w.cfg,w.tiles,w.flat,p);
                };
                finish(w.state,&ptrs);
                if(check){
                    // The last wave writes output only; the accumulated previous waves remain available.
                    std::vector<uint32_t> reference((bytes+3)/4);
                    auto stock=w.state;stock.output=reference.data();
                    finish(stock,nullptr);
                    if(std::memcmp(w.state.output,reference.data(),bytes))
                        throw std::runtime_error("R05 final output disagrees with stock");
                }
                return RK_NPU_OK;
            },&w);
        }

        if (state.swiglu_pairs) {
            if (state.half || cfg.N % 64) return RK_NPU_ERR_PARAM;
            RK_NPU_TRACE_EVENT("rknpu.detail", "w4a8.swiglu_epilogue", "M", cfg.M / 2,
                "F", cfg.N / 2, "cpu_threads", cfg.cpu_threads);
            return w4a8_reduce_swiglu(state, cfg, src, wave == 0);
        } else if (state.half) {
            if (wave == 0)
                reduce_tiles<true, true, true>(state, cfg, tiles, src);
            else
                reduce_tiles<false, true, true>(state, cfg, tiles, src);
        } else {
            if (wave == 0)
                reduce_tiles<true, true, false>(state, cfg, tiles, src);
            else
                reduce_tiles<false, true, false>(state, cfg, tiles, src);
        }
    } else if (wave == 0)
        reduce_tiles<true, false, false>(state, cfg, tiles, src);
    else
        reduce_tiles<false, false, false>(state, cfg, tiles, src);
    return RK_NPU_OK;
}

int w4a8_reduce(void *user, const I4Plan &plan, int wave, const int16_t *src) {
    return user ? w4a8_reduce_tiles(*static_cast<W4A8Reduction *>(user), plan.config(),
                                    plan.tiles(), wave, plan.wave_count(), src)
                : RK_NPU_ERR_PARAM;
}

void w4a8_dequant(int M, int N, const int32_t *acc, const float *a_scale, const float *w_scale,
                  bool half, void *output, int threads) {
#pragma omp parallel for num_threads(threads)                                                      \
    schedule(static) if (threads > 1 && int64_t(M) * N >= 8192)
    for (int m = 0; m < M; ++m) {
        const auto *row = acc + size_t(m) * N;
        int n = 0;
#if defined(__aarch64__)
        const auto as = vdupq_n_f32(a_scale[m]);
        for (; n + 4 <= N; n += 4) {
            const auto y =
                vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(row + n)), as), vld1q_f32(w_scale + n));
            if (!half)
                vst1q_f32(static_cast<float *>(output) + size_t(m) * N + n, y);
            else {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                vst1_u16(static_cast<uint16_t *>(output) + size_t(m) * N + n,
                         vreinterpret_u16_f16(vcvt_f16_f32(y)));
#else
                float tmp[4];
                vst1q_f32(tmp, y);
                for (int j = 0; j < 4; ++j)
                    static_cast<uint16_t *>(output)[size_t(m) * N + n + j] =
                        rknpu2_matmul_open::bits::float_to_half(tmp[j]);
#endif
            }
        }
#endif
        for (; n < N; ++n) {
            const float y = (float(row[n]) * a_scale[m]) * w_scale[n];
            if (half)
                static_cast<uint16_t *>(output)[size_t(m) * N + n] = rknpu2_matmul_open::bits::float_to_half(y);
            else
                static_cast<float *>(output)[size_t(m) * N + n] = y;
        }
    }
}
} // namespace rknpu2_matmul_open::detail
