// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace s02 {
struct LinearNativeTask {
    std::vector<uint64_t> words;
    std::array<size_t,3> registers;
    size_t a_offset,b_offset,a_bytes,b_bytes,c_bytes;
};
using LinearNativeTasks=std::array<std::vector<LinearNativeTask>,3>;
using LinearPartials=std::array<std::vector<const std::byte*>,3>;
struct NativeKey { const void* workspace; uint64_t weight_iova; unsigned ordinal,domain,mask,group=0; };
struct NativeCall {
    void* state;
    int (*build)(void*,LinearNativeTasks&);
    int (*pack)(void*,std::byte*,size_t,unsigned slot);
    int (*reduce)(void*,const LinearPartials&,int slot);
    const std::byte* weights;
    size_t weight_bytes;
    unsigned deferred_groups=0; // number of prior consecutive groups to consume
    int (*reduce_groups)(void*,const std::vector<LinearPartials>&,int slot)=nullptr;
    bool slotwise_reduce=false; // -1 requests the original ordered all-slot reducer
    uint64_t plan_id=0;
    int (*prepare_input)(void*)=nullptr;
};
int native_linear(const NativeKey&,const NativeCall&,uint64_t deadline);
int start_native(const char* device);
const char* runtime_mode();
void close_native() noexcept;
int native_w4_key(NativeKey&,uint64_t& deadline);
int native_commit_w4(bool planned);
bool selected();
bool selected_chain();
int w8_group_key(NativeKey&,int waves,uint64_t& deadline,bool& fixture);
int w8_partial(unsigned slot,size_t task,int wave,int col,int n,const int32_t*,int32_t*);
int w8_commit(unsigned group);
}
