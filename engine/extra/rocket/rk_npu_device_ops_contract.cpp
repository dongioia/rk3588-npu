// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rk_npu_device_ops_contract.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace t2::npu {
namespace {
constexpr uint64_t iova_end = UINT64_C(1)<<32;
constexpr uint64_t page = 4096;
constexpr size_t max_tasks = 4095;
constexpr size_t max_words_per_task = 2 * 65536; // PC DATA_AMOUNT is 16 bits

constexpr bool same(Domain a, Domain b) { return a.id==b.id && a.generation==b.generation; }
constexpr bool same(Id a, Id b) {
    return same(a.domain,b.domain) && a.allocation==b.allocation && a.generation==b.generation;
}
constexpr uint64_t word(uint16_t target, uint16_t reg, uint32_t value) {
    return uint64_t(target)<<48 | uint64_t(value)<<16 | reg;
}
// Rocket target/offset definitions: T0 donor npu_hw.h and rkt_registers.h.
// Linking format: rocket_chain.c rkt_chain_pack_at, with no body mutation.
constexpr uint16_t pc=0x101, pre_enable=0x41, enable=0x81, addr=0x10, amount=0x14, operation=8;
constexpr uint64_t no_value = UINT64_C(0xffff00000000ffff);
}

Status w4_coordinate(uint64_t padded_k,uint64_t padded_n,uint64_t k,uint64_t n,W4Coordinate* out) {
    // The layout is [N/64,K/32,64,16 packed bytes], high nibble first.
    // Same order as original rk_npu_i4_cpu.cpp::pack_i4_weights.
    if (!out || !padded_k || !padded_n || padded_k%32 || padded_n%64 || k>=padded_k || n>=padded_n ||
        padded_k/2 > std::numeric_limits<uint64_t>::max()/padded_n) return Status::invalid;
    *out={(((n/64)*(padded_k/32)+k/32)*64+n%64)*16+(k%32)/2, uint8_t(k%2?0:4)};
    return Status::ok;
}

Status resolve_view(const Bo& bo,View v,uint32_t* result) {
    if (!result || !same(bo.id,v.base) || !bo.id.domain.generation || !bo.id.allocation || !bo.id.generation ||
        !bo.native_handle || bo.iova%page || bo.iova>=iova_end || !bo.capacity ||
        bo.capacity%page || bo.capacity>iova_end-bo.iova || !v.size || v.offset>=bo.capacity ||
        v.size>bo.capacity-v.offset) return Status::invalid;
    *result=uint32_t(bo.iova+v.offset);
    return Status::ok;
}

Status pack_job(const Bo& bo,View view,bool chain,ArrayRef<ArrayRef<uint64_t>> programs,Packed* out) {
    uint32_t base=0;
    if (!out || !programs.data || !programs.size || programs.size>max_tasks || (!chain && programs.size!=1) ||
        resolve_view(bo,view,&base)!=Status::ok || base%16 || view.size%8) return Status::invalid;
    std::vector<size_t> offsets;
    offsets.reserve(programs.size);
    size_t total=0;
    for (size_t i=0;i<programs.size;++i) {
        const auto p=programs.data[i];
        if (!p.data || p.size<5 || p.size>max_words_per_task) return Status::invalid;
        const auto tail=p.data+p.size-4;
        if (tail[0]!=0 || tail[1]!=word(pc,amount,0) || tail[2]!=word(pre_enable,0,0) ||
            (tail[3]&no_value)!=word(enable,operation,0) || tail[3]==word(enable,operation,0)) return Status::invalid;
        offsets.push_back(total);
        total+=chain ? ((p.size+1)&~size_t{1}) : p.size;
        if (total>view.size/8) return Status::invalid;
    }
    Packed packed;
    packed.words.resize(total); // also zeroes alignment padding
    packed.tasks.reserve(programs.size);
    for (size_t i=0;i<programs.size;++i) {
        const auto p=programs.data[i];
        const auto offset=offsets[i];
        std::copy_n(p.data,p.size,packed.words.data()+offset);
        if (chain) {
            const bool next=i+1<programs.size;
            if (next) packed.words[offset+p.size-4]=word(pc,addr,uint32_t(base+offsets[i+1]*8));
            const size_t count=next?programs.data[i+1].size:p.size;
            packed.words[offset+p.size-3]=word(pc,amount,uint32_t((count+1)/2-1));
        }
        // Last chain link remains inert. The ABI count includes all presented
        // words (body+tail), excludes padding and is not BSP regcfg_amount.
        packed.tasks.push_back(Task{uint32_t(base+offset*8),uint32_t(p.size)});
    }
    *out=std::move(packed);
    return Status::ok;
}
} // namespace t2::npu
