// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef T2_RK_NPU_DEVICE_OPS_CONTRACT_HPP
#define T2_RK_NPU_DEVICE_OPS_CONTRACT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace t2::npu {

enum class Status { ok, invalid, unsupported, busy, native_failure, uncertain };
struct Result { Status status; int native_rc; }; // native rc belongs to the failing call
struct Domain { uint64_t id, generation; }; // minted by backend; never inferred from a handle
struct Id { Domain domain; uint64_t allocation, generation; };
struct Bo { Id id; uint64_t capacity, iova; uint32_t native_handle; };
struct View { Id base; uint64_t offset, size; }; // borrowed; never releases the base
struct Mapping { Id base; void* addr; uint64_t actual_bytes; }; // full base, no implicit lifetime transfer
struct JobId { Domain owner; uint64_t sequence; };
enum class Access { read, write };
enum class Sync { to_device, to_cpu };
enum class Abi { vendor, rocket_legacy, rocket_1_1 };
struct Caps { Abi abi; bool chain, cross_domain_dma_buf; };
template<class T> struct ArrayRef { const T* data; std::size_t size; };

struct Task { uint32_t iova, regcmd_count; };
struct Job {
    View regcmd;
    ArrayRef<Task> tasks;
    ArrayRef<View> inputs, outputs;
    bool chain;
};

// These operations are delta contracts, not permission to open a live device.
// Map/CPU begin/end are on the base; the logical range is still recorded. Rocket
// may synchronize a whole BO. No write/repack while either readers or writers
// hold it; no release/unmap while jobs or CPU access own a reference.
struct DeviceOps {
    Result (*open)(void*, uint32_t logical_domain, Domain*);
    Result (*close)(void*, Domain);
    Result (*bo_create)(void*, Domain, uint64_t bytes, Bo*);
    Result (*bo_release)(void*, Id);
    Result (*bo_map)(void*, Id, Mapping*);
    Result (*bo_unmap)(void*, Mapping);
    Result (*bo_import)(void*, Domain, int borrowed_dmabuf, Bo*);
    Result (*bo_export)(void*, Id, int* newly_owned_dmabuf);
    Result (*cpu_begin)(void*, View, Access);
    Result (*cpu_end)(void*, View, Access);
    Result (*bo_sync)(void*, View, Sync);
    Result (*submit)(void*, Domain, const Job&, JobId*);
    // Resolves all outputs/writers and retains references on uncertain return.
    // Neither a submit acknowledgment nor a partial wait publishes completion.
    Result (*wait)(void*, JobId, uint64_t absolute_deadline_ns);
    Result (*caps)(void*, Domain, Caps*);
};

struct W4Coordinate { uint64_t byte; uint8_t shift; };
Status w4_coordinate(uint64_t padded_k, uint64_t padded_n, uint64_t k, uint64_t n, W4Coordinate* out);
Status resolve_view(const Bo&, View, uint32_t* iova);

struct Packed {
    std::vector<uint64_t> words;
    std::vector<Task> tasks;
};
// Inputs already use a terminal Rocket trailer. This pure transform cannot
// reinterpret a BSP trailer or change a job's partition. Install the result
// only after the backend proves exclusive CPU write access to the regcmd BO.
Status pack_job(const Bo&, View, bool chain,
                ArrayRef<ArrayRef<uint64_t>> programs, Packed*);

} // namespace t2::npu
#endif
