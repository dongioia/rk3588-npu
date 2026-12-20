// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "rk_npu_w4a8_cpu.h"
#include "s02_linear.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace s02 {
// One immutable partition per chain. No model data, token pointers or device
// addresses in the templates. The scratch buffer belongs to the serial caller.
class W4Plan {
    struct Wave { int k0,k,pk; size_t offset; };
    struct Slot { size_t first=0, count=0; };
    std::array<Slot,3> slots_{};
    std::vector<Wave> waves_;
    LinearNativeTasks tasks_;
    std::vector<std::byte> packed_;
    size_t bytes_=0;
    unsigned mask_=0;
    uint64_t id_=0;
    static void check(bool ok) {
        if(!ok) throw std::invalid_argument("invalid Rocket W4 partition");
    }
    int pack_into(const rknpu2_matmul_open::detail::W4A8Input& input,std::byte* dst) const {
        auto copy=input;
        for(const auto& w:waves_){
            const rk_npu_i4_input_tile tile{0,2,w.k0,w.k,w.pk,
                reinterpret_cast<uint8_t*>(dst+w.offset),uint64_t(w.pk)};
            if(int rc=rknpu2_matmul_open::detail::w4a8_pack(&copy,&tile))return rc;
        }
        return RK_NPU_OK;
    }
public:
    W4Plan()=default;
    W4Plan(const W4Plan&)=delete;
    W4Plan& operator=(const W4Plan&)=delete;
    uint64_t id() const { return id_; }
    size_t bytes() const { return bytes_; }
    size_t first(unsigned slot) const { return slots_.at(slot).first; }
    const LinearNativeTasks& tasks() const { return tasks_; }

    template<class Chain>
    void begin(const Chain& p,const uint32_t* starts,const uint32_t* counts,const char* mode) {
        check(!mask_ && !id_);
        if(!mode || !*mode || !std::strcmp(mode,"off"))return;
        const bool shared=!std::strcmp(mode,"shared");
        check(shared || !std::strcmp(mode,"direct"));
        if(p.cfg.M!=2 || p.layout!=rknpu2_matmul_open::detail::I4InputLayout::Native ||
           (p.cfg.npu_core_mask!=3 && p.cfg.npu_core_mask!=7))return;
        mask_=p.cfg.npu_core_mask;
        size_t base=0;
        for(unsigned s=0;s<3;++s){
            if(!(mask_&(1u<<s))){check(!counts[s]);continue;}
            check(starts[s]==base && counts[s] && counts[s]<=p.tiles.size()-base);
            slots_[s]={base,counts[s]};
            base+=counts[s];
        }
        check(base==p.tiles.size() && !p.waves.empty());
        int k=0;
        for(const auto& w:p.waves){
            check(w.k0==k && w.k>0 && w.k<=p.cfg.K-k && w.pk>=w.k && w.pk%32==0 &&
                  w.input_offset==bytes_ && size_t(w.pk)<=UINT32_MAX-bytes_);
            waves_.push_back({w.k0,w.k,w.pk,bytes_});
            k+=w.k;
            bytes_+=w.pk;
        }
        check(k==p.cfg.K);
        if(shared)packed_.resize(bytes_);
    }

    // Capture the existing compiler's register body before PC links are added.
    void append(unsigned slot,size_t wave,int n,size_t weight,const std::vector<uint64_t>& words) {
        if(!mask_)return;
        check(!id_ && slot<3 && (mask_&(1u<<slot)) && n>0 && n%64==0);
        const auto& w=waves_.at(wave);
        auto& dst=tasks_[slot];
        check(dst.size()/slots_[slot].count==wave);
        LinearNativeTask t{words,{},w.offset,weight,size_t(w.pk),size_t(n)*w.pk/2,size_t(n)*4};
        constexpr uint64_t tags[]{0x0201000000001070ull,0x0201000000001110ull,0x1001000000004020ull};
        t.registers.fill(SIZE_MAX);
        for(size_t i=0;i<t.words.size();++i){
            const auto tag=t.words[i]&UINT64_C(0xffff00000000ffff);
            for(unsigned r=0;r<3;++r)if(tag==tags[r]){
                check(t.registers[r]==SIZE_MAX);
                t.registers[r]=i;
                t.words[i]=tag;
            }
        }
        for(auto r:t.registers)check(r!=SIZE_MAX);
        t.words.insert(t.words.end(),{0,0x0101000000000014ull,0x0041000000000000ull,0x00810000000d0008ull});
        dst.push_back(std::move(t));
    }
    void seal() {
        if(!mask_)return;
        check(!id_);
        for(unsigned s=0;s<3;++s)check(tasks_[s].size()==slots_[s].count*waves_.size());
        static std::atomic<uint64_t> next{1};
        id_=next.fetch_add(1,std::memory_order_relaxed);
        check(id_!=0);
    }
    int prepare_input(const rknpu2_matmul_open::detail::W4A8Input& input) {
        if(!id_)return RK_NPU_ERR_PARAM;
        return packed_.empty()?RK_NPU_OK:pack_into(input,packed_.data());
    }
    int pack(const rknpu2_matmul_open::detail::W4A8Input& input,
             std::byte* dst,size_t len,unsigned slot) const {
        if(!id_ || slot>=3 || !(mask_&(1u<<slot)) || !dst || len!=bytes_)return RK_NPU_ERR_PARAM;
        if(packed_.empty())return pack_into(input,dst);
        std::memcpy(dst,packed_.data(),bytes_);
        return RK_NPU_OK;
    }
};
}
