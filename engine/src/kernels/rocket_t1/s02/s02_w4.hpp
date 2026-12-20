// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "rk_npu_w4a8_chain.h"
#include "rk_npu_w4a8_cpu.h"
#include "rk_npu_i4_regs.h"
#include "s02_linear.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace s02 {
bool selected();
bool selected_chain();
int nonchain_w4_key(NativeKey&,unsigned wave,int waves,uint64_t& deadline,bool& fixture);
int nonchain_w4_partial(unsigned slot,size_t task,int wave,int col,int n,const int16_t*,int16_t*);
int nonchain_w4_commit(unsigned wave);
bool fixture_w4_ready();
int fixture_w4_partial(int wave,int col,int native_n,int16_t* out);
int fixture_commit_w4();

using W4Partials = std::array<std::vector<const std::byte*>,3>;
template<class TileAt>
int reduce_local_w4(const rknpu2_matmul_open::detail::W4A8Reduction& reduction,
                    const rk_npu_i4_config& cfg, const W4Partials& partials,
                    int wave, int waves, bool two, TileAt tile_at,int only=-1) {
    using namespace rknpu2_matmul_open::detail;
    if (reduction.swiglu_pairs && wave+1==waves) {
        if (reduction.half || cfg.N%64 || (two && waves!=2)) return RK_NPU_ERR_PARAM;
        const auto resolve=[&](uint64_t offset,int rows,int w) -> const int16_t* {
            for (unsigned slot=0;slot<3;++slot) {
                if(partials[slot].size()%waves) return nullptr;
                const size_t n=partials[slot].size()/waves;
                for (size_t j=0;j<n;++j) {
                    const auto& t=tile_at(slot,j);
                    const uint64_t start=t.output_offset/2, count=uint64_t(t.n)*t.m;
                    if (offset<start || offset-start>=count) continue;
                    if (uint64_t(rows)*64>count-(offset-start)) return nullptr;
                    const auto* p=partials[slot][w*n+j];
                    return p ? reinterpret_cast<const int16_t*>(p)+(offset-start) : nullptr;
                }
            }
            return nullptr;
        };
        std::vector<W4A8PairViews> views;
        views.reserve(reduction.swiglu_pairs->size());
        for (const auto& pair:*reduction.swiglu_pairs) {
            const int first=two ? 0 : wave;
            W4A8PairViews v{resolve(pair.gate_partial,pair.rows,first),
                           resolve(pair.up_partial,pair.rows,first),nullptr,nullptr};
            if(two) {
                v.gate_second=resolve(pair.gate_partial,pair.rows,1);
                v.up_second=resolve(pair.up_partial,pair.rows,1);
            }
            if(!v.gate || !v.up || (two && (!v.gate_second || !v.up_second))) return RK_NPU_ERR_SUBMIT;
            views.push_back(v);
        }
        return w4a8_reduce_swiglu_views(reduction,cfg,views.data(),two || wave==0,two);
    }
    for (unsigned slot=0;slot<3;++slot) {
        if(only>=0 && unsigned(only)!=slot)continue;
        if(partials[slot].size()%waves) return RK_NPU_ERR_SUBMIT;
        const size_t n=partials[slot].size()/waves;
        for(size_t j=0;j<n;++j) {
            auto t=tile_at(slot,j);
            auto local=reduction;
            local.accumulator+=t.output_offset/4;
            t.output_offset=0;
            const int rc=w4a8_reduce_tiles(local,cfg,{t},wave,waves,
                reinterpret_cast<const int16_t*>(partials[slot][wave*n+j]));
            if(rc) return rc;
        }
    }
    return RK_NPU_OK;
}

// Serial T1 wave dispatch. Preserve the original K-wave order and consume
// each slot's native INT16 partials before advancing to the next wave.
inline int run_nonchain_w4(const rknpu2_matmul_open::detail::I4Plan& plan,
                           const rknpu2_matmul_open::detail::I4Weights& weights,
                           rknpu2_matmul_open::detail::W4A8Input& input,
                           const rknpu2_matmul_open::detail::W4A8Reduction& reduction,
                           unsigned domain) {
    using namespace rknpu2_matmul_open::detail;
    const auto& cfg=plan.config();
    const auto& wc=weights.config();
    const auto& mem=weights.memory();
    const bool fused=reduction.swiglu_pairs!=nullptr;
    if(cfg.M!=2 || input.layout!=I4InputLayout::Native || plan.retains_partials() || (fused && plan.wave_count()!=2) ||
       wc.K!=cfg.K || wc.N!=cfg.N || wc.k_tile!=cfg.k_tile || !mem.vaddr || mem.iommu_domain_id!=domain ||
       (cfg.npu_core_mask!=3 && cfg.npu_core_mask!=7)) return RK_NPU_ERR_SUBMIT;
    try {
        const auto& tiles=plan.tiles();
        const uint32_t starts[]{plan.segment_start(0),plan.segment_start(1),plan.segment_start(2)};
        const uint32_t counts[]{plan.segment_count(0),plan.segment_count(1),plan.segment_count(2)};
        std::array<std::array<std::vector<std::vector<int16_t>>,3>,2> fixture_storage;
        std::vector<LinearPartials> fixture_groups;
        size_t weight_wave=0;
        for(int wave=0;wave<plan.wave_count();++wave) {
            struct State {
                const rk_npu_i4_config& cfg;
                W4A8Input& input;
                const W4A8Reduction& reduction;
                const std::vector<I4Tile>& tiles;
                const uint32_t* starts;
                const uint32_t* counts;
                int wave,waves,k0,k,pk;
                size_t b;
            } s{cfg,input,reduction,tiles,starts,counts,wave,plan.wave_count(),wave*cfg.k_tile,0,0,weight_wave};
            s.k=std::min(cfg.k_tile,cfg.K-s.k0);
            s.pk=(s.k+31)/32*32;
            weight_wave+=size_t(s.pk)*((cfg.N+63)/64*64)/2;
            NativeKey key{&plan,mem.dma_addr,0,domain,unsigned(cfg.npu_core_mask)};
            uint64_t deadline=0;
            bool fixture=false;
            if(nonchain_w4_key(key,unsigned(wave),s.waves,deadline,fixture)) return RK_NPU_ERR_SUBMIT;
            NativeCall call{&s,
                [](void* opaque,LinearNativeTasks& tasks) -> int {
                    const auto& x=*static_cast<State*>(opaque);
                    for(unsigned slot=0;slot<3;++slot) for(size_t j=0;j<x.counts[slot];++j) {
                        const auto& t=x.tiles.at(x.starts[slot]+j);
                        LinearNativeTask body{{},{},0,x.b+size_t(t.n0)*x.pk/2,
                                              size_t(x.pk),size_t(t.n)*x.pk/2,size_t(t.n)*4};
                        int rc=make_i4_regs(t.m,x.pk,t.n,0,0,0,body.words,I4InputLayout::Native);
                        if(rc) return rc;
                        constexpr uint64_t mask=UINT64_C(0xffff00000000ffff);
                        constexpr uint64_t tags[]{0x0201000000001070ull,0x0201000000001110ull,0x1001000000004020ull};
                        body.registers.fill(SIZE_MAX);
                        for(size_t i=0;i<body.words.size();++i) for(unsigned role=0;role<3;++role) {
                            if((body.words[i]&mask)!=tags[role]) continue;
                            if(body.registers[role]!=SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                            body.registers[role]=i;
                        }
                        for(auto reg:body.registers) if(reg==SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                        body.words.insert(body.words.end(),{0,0x0101000000000014ull,0x0041000000000000ull,0x00810000000d0008ull});
                        tasks[slot].push_back(std::move(body));
                    }
                    return RK_NPU_OK;
                },
                [](void* opaque,std::byte* dest,size_t bytes,unsigned) -> int {
                    auto& x=*static_cast<State*>(opaque);
                    if(bytes!=size_t(x.pk)) return RK_NPU_ERR_SUBMIT;
                    std::memset(dest,0,bytes);
                    const rk_npu_i4_input_tile tile{0,2,x.k0,x.k,x.pk,reinterpret_cast<uint8_t*>(dest),bytes};
                    return w4a8_pack(&x.input,&tile);
                },
                [](void* opaque,const std::array<std::vector<const std::byte*>,3>& partials,int only) -> int {
                    const auto& x=*static_cast<State*>(opaque);
                    for(unsigned slot=0;slot<3;++slot) {
                        if(only>=0 && unsigned(only)!=slot)continue;
                        if(partials[slot].size()!=x.counts[slot]) return RK_NPU_ERR_SUBMIT;
                        for(size_t j=0;j<partials[slot].size();++j) {
                            auto t=x.tiles.at(x.starts[slot]+j);
                            const auto* p=reinterpret_cast<const int16_t*>(partials[slot][j]);
                            int rc=nonchain_w4_partial(slot,j,x.wave,t.n0,t.n,p,nullptr);
                            if(rc) return rc;
                            auto local=x.reduction;
                            local.accumulator+=t.output_offset/4;
                            t.output_offset=0;
                            rc=w4a8_reduce_tiles(local,x.cfg,{t},x.wave,x.waves,p);
                            if(rc) return rc;
                        }
                    }
                    return RK_NPU_OK;
                },static_cast<const std::byte*>(mem.vaddr),size_t(mem.size)};
            call.slotwise_reduce=!fused;
            if(fused) {
                call.reduce=nullptr;
                if(wave==1) {
                    call.deferred_groups=1;
                    call.reduce_groups=[](void* opaque,const std::vector<LinearPartials>& groups,int) -> int {
                        const auto& x=*static_cast<State*>(opaque);
                        if(groups.size()!=2) return RK_NPU_ERR_SUBMIT;
                        W4Partials views;
                        const auto tile=[&](unsigned slot,size_t j) -> const I4Tile& {
                            return x.tiles.at(x.starts[slot]+j);
                        };
                        for(unsigned slot=0;slot<3;++slot) for(unsigned w=0;w<2;++w) {
                            if(groups[w][slot].size()!=x.counts[slot]) return RK_NPU_ERR_SUBMIT;
                            for(size_t j=0;j<groups[w][slot].size();++j) {
                                const auto& t=tile(slot,j);
                                const auto* p=groups[w][slot][j];
                                const int rc=nonchain_w4_partial(slot,j,int(w),t.n0,t.n,
                                    reinterpret_cast<const int16_t*>(p),nullptr);
                                if(rc) return rc;
                                views[slot].push_back(p);
                            }
                        }
                        return reduce_local_w4(x.reduction,x.cfg,views,1,2,true,tile);
                    };
                }
            }
            if(fixture) {
                if(fused && wave==0) fixture_groups.resize(2);
                for(unsigned slot=0;slot<3;++slot) if(counts[slot]) {
                    std::vector<std::byte> a(s.pk);
                    int rc=call.pack(&s,a.data(),a.size(),slot);
                    if(rc) return rc;
                    for(size_t j=0;j<counts[slot];++j) {
                        auto t=tiles.at(starts[slot]+j);
                        if(fused) {
                            auto& storage=fixture_storage[wave][slot];
                            storage.emplace_back(size_t(t.n)*2);
                            auto* p=storage.back().data();
                            rc=nonchain_w4_partial(slot,j,wave,t.n0,t.n,nullptr,p);
                            if(rc) return rc;
                            fixture_groups[wave][slot].push_back(reinterpret_cast<const std::byte*>(p));
                            continue;
                        }
                        std::vector<int16_t> p(size_t(t.n)*2);
                        rc=nonchain_w4_partial(slot,j,wave,t.n0,t.n,nullptr,p.data());
                        if(rc) return rc;
                        auto local=reduction;
                        local.accumulator+=t.output_offset/4;
                        t.output_offset=0;
                        rc=w4a8_reduce_tiles(local,cfg,{t},wave,s.waves,p.data());
                        if(rc) return rc;
                    }
                }
                if(fused && call.reduce_groups) {
                    const int rc=call.reduce_groups(&s,fixture_groups,-1);
                    if(rc) return rc;
                }
            } else if(native_linear(key,call,deadline)) return RK_NPU_ERR_SUBMIT;
            if(nonchain_w4_commit(unsigned(wave))) return RK_NPU_ERR_SUBMIT;
        }
        return RK_NPU_OK;
    } catch (...) { return RK_NPU_ERR_SUBMIT; }
}

template<class Chain>
struct W4CallState {
    Chain& p;
    const rknpu2_matmul_open::detail::W4A8Input& input;
    const rknpu2_matmul_open::detail::W4A8Reduction& reduction;
};

template<class Chain>
NativeCall make_w4_call(W4CallState<Chain>& state,const std::byte* weights,size_t weight_bytes) {
    using namespace rknpu2_matmul_open::detail;
    using State=W4CallState<Chain>;
    auto& p=state.p;
    return NativeCall{&state,
        [](void* opaque,LinearNativeTasks& tasks) -> int {
            const auto& q=static_cast<State*>(opaque)->p;
            if(q.rocket_plan.id()){
                tasks=q.rocket_plan.tasks();
                return RK_NPU_OK;
            }
            size_t base=0;
            for (unsigned s=0;s<3;++s) {
                const size_t n=q.counts[s]/q.waves.size();
                if (q.counts[s]%q.waves.size() || base+n>q.tiles.size()) return RK_NPU_ERR_SUBMIT;
                for(size_t wave=0;wave<q.waves.size();++wave) for(size_t j=0;j<n;++j) {
                    const auto& t=q.tiles[base+j]; const auto& w=q.waves[wave];
                    const auto b=q.weight_offsets.at(q.starts[s]+wave*n+j);
                    LinearNativeTask item{{},{},size_t(w.input_offset),size_t(b),size_t(w.pk),
                                          size_t(t.n)*w.pk/2,size_t(t.n)*4};
                    int rc=make_i4_regs(t.m,w.pk,t.n,0,0,0,item.words,q.layout);
                    if(rc) return rc;
                    constexpr uint64_t mask=UINT64_C(0xffff00000000ffff);
                    constexpr uint64_t tags[]{0x0201000000001070ull,0x0201000000001110ull,0x1001000000004020ull};
                    item.registers.fill(SIZE_MAX);
                    for(size_t k=0;k<item.words.size();++k) for(unsigned role=0;role<3;++role) {
                        if((item.words[k]&mask)!=tags[role]) continue;
                        if(item.registers[role]!=SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                        item.registers[role]=k;
                    }
                    for(auto reg:item.registers) if(reg==SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                    item.words.insert(item.words.end(), {0,0x0101000000000014ull,0x0041000000000000ull,0x00810000000d0008ull});
                    tasks[s].push_back(std::move(item));
                }
                base+=n;
            }
            return base==q.tiles.size() ? RK_NPU_OK : RK_NPU_ERR_SUBMIT;
        },
        [](void* opaque,std::byte* dest,size_t bytes,unsigned slot) -> int {
            auto& v=*static_cast<State*>(opaque);
            if(v.p.rocket_plan.id())return v.p.rocket_plan.pack(v.input,dest,bytes,slot);
            auto input_copy=v.input;
            for(const auto& w:v.p.waves) {
                if(w.input_offset>bytes || size_t(w.pk)>bytes-w.input_offset) return RK_NPU_ERR_SUBMIT;
                const rk_npu_i4_input_tile tile{0,2,w.k0,w.k,w.pk,
                    reinterpret_cast<uint8_t*>(dest+w.input_offset),uint64_t(w.pk)};
                const int rc=w4a8_pack(&input_copy,&tile);
                if(rc) return rc;
            }
            return RK_NPU_OK;
        },
        [](void* opaque,const std::array<std::vector<const std::byte*>,3>& partials,int only) -> int {
            const auto& v=*static_cast<State*>(opaque);
            const int waves=int(v.p.waves.size());
            const bool two=waves==2 && v.reduction.swiglu_pairs;
            const auto tile=[&](unsigned slot,size_t j) -> const I4Tile& {
                const size_t first=v.p.rocket_plan.id()?v.p.rocket_plan.first(slot):v.p.starts[slot]/waves;
                return v.p.tiles.at(first+j);
            };
            for(int wave=two ? 1 : 0;wave<waves;++wave) {
                const int rc=reduce_local_w4(v.reduction,v.p.cfg,partials,wave,waves,two,tile,only);
                if(rc) return rc;
            }
            return RK_NPU_OK;
        },weights,weight_bytes,0,nullptr,!state.reduction.swiglu_pairs,p.rocket_plan.id(),
        p.rocket_plan.id()?+[](void* opaque) -> int {
            auto& v=*static_cast<State*>(opaque);
            return v.p.rocket_plan.prepare_input(v.input);
        }:nullptr};
}

template<class Chain>
int run_native_w4(Chain& p,const rknpu2_matmul_open::detail::I4Weights& weights,
                  const rknpu2_matmul_open::detail::W4A8Input& input,
                  const rknpu2_matmul_open::detail::W4A8Reduction& reduction) {
    using namespace rknpu2_matmul_open::detail;
    W4CallState<Chain> state{p,input,reduction};
    const auto& wmem=weights.memory();
    const auto& wc=weights.config();
    if (!wmem.vaddr || wmem.ctx_id!=p.domain->ctx->id || wmem.iommu_domain_id!=p.domain->id ||
        wc.K!=p.cfg.K || wc.N!=p.cfg.N || wc.k_tile!=p.cfg.k_tile) return RK_NPU_ERR_DOMAIN;
    NativeKey key{&p,wmem.dma_addr,0,unsigned(p.domain->id),unsigned(p.cfg.npu_core_mask)};
    uint64_t deadline=0;
    if (native_w4_key(key,deadline)) return RK_NPU_ERR_SUBMIT;
    const auto call=make_w4_call(state,static_cast<const std::byte*>(wmem.vaddr),size_t(wmem.size));
    return native_linear(key,call,deadline) ? RK_NPU_ERR_SUBMIT : native_commit_w4(call.plan_id!=0);
}

// S02's existing engine fixture injects reference W4 partials rather than
// executing DMA. Exercise the native packer and reducer on slot-local storage;
// do not route the injected output through the adapter's flat C arena.
template<class Chain>
int run_w4(Chain& p,const rknpu2_matmul_open::detail::I4Weights& weights,
           const rknpu2_matmul_open::detail::W4A8Input& input,
           const rknpu2_matmul_open::detail::W4A8Reduction& reduction,rk_npu_i4_timings& times) {
    using namespace rknpu2_matmul_open::detail;
    times={};
    try {
        if (p.waves.empty() || p.cfg.M!=2 || p.layout!=I4InputLayout::Native ||
            !reduction.accumulator || (p.cfg.npu_core_mask!=3 && p.cfg.npu_core_mask!=7)) {
            std::fprintf(stderr,"S02_STOP mode=T1 kind=linear reason=unsupported-w4-fixture-geometry\n");
            return RK_NPU_ERR_SUBMIT;
        }
        if (!fixture_w4_ready()) return run_native_w4(p,weights,input,reduction);
        std::array<std::vector<std::pair<I4Tile,std::vector<int16_t>>>,3> slots;
        const unsigned cores=__builtin_popcount(unsigned(p.cfg.npu_core_mask));
        size_t tile_index=0;
        for (unsigned slot=0;slot<cores;++slot) {
            if (!p.counts[slot] || p.counts[slot]%p.waves.size()) return RK_NPU_ERR_SUBMIT;
            for (size_t j=0;j<p.counts[slot]/p.waves.size();++j) {
                const auto& t=p.tiles.at(tile_index++);
                if (t.m!=2 || t.m0 || t.n<=0 || t.n%8) return RK_NPU_ERR_SUBMIT;
                slots[slot].push_back({t,std::vector<int16_t>(size_t(t.n)*2*p.waves.size())});
            }
        }
        if (tile_index!=p.tiles.size()) return RK_NPU_ERR_SUBMIT;
        for (unsigned slot=0;slot<cores;++slot) {
            std::vector<uint8_t> packed(size_t(p.waves.back().input_offset)+p.waves.back().pk);
            for (size_t wave=0;wave<p.waves.size();++wave) {
                const auto& w=p.waves[wave];
                const rk_npu_i4_input_tile tile{0,2,w.k0,w.k,w.pk,packed.data()+w.input_offset,uint64_t(w.pk)};
                auto input_copy=input;
                const int rc=w4a8_pack(&input_copy,&tile);
                if (rc) return rc;
                for (auto& [t,partials]:slots[slot]) {
                    const int err=fixture_w4_partial(int(wave),t.n0,t.n,partials.data()+wave*t.n*2);
                    if (err) return err;
                }
            }
        }
        W4Partials views;
        const int waves=int(p.waves.size());
        const bool two=waves==2 && reduction.swiglu_pairs;
        for(unsigned slot=0;slot<cores;++slot)
            for(int wave=0;wave<waves;++wave)
                for(const auto& [t,partials]:slots[slot])
                    views[slot].push_back(reinterpret_cast<const std::byte*>(partials.data()+wave*t.n*2));
        const auto tile=[&](unsigned slot,size_t j) -> const I4Tile& { return slots[slot].at(j).first; };
        for(int wave=two ? 1 : 0;wave<waves;++wave) {
            const int rc=reduce_local_w4(reduction,p.cfg,views,wave,waves,two,tile);
            if (rc) return rc;
        }
        return fixture_commit_w4();
    } catch (...) {
        return RK_NPU_ERR_SUBMIT;
    }
}
}
