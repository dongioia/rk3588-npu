// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "rk_npu_bo_ledger.hpp"
#include <cstdint>
#include <map>

namespace t2::npu {
// A single admitted DRM fd in a single logical domain. Admission/name/version
// are supplied by the caller, not guessed by issuing a workload. On any
// uncertain submission or wait, the caller must stop and keep the fd/objects
// until the campaign guard isolates and proves process teardown.
struct RocketIo {
    // Each callback returns 0 or the negative errno captured at its boundary.
    int (*device_ioctl)(void*,int,unsigned long,void*);
    int (*chain_master)(void*); // 0/1 if trustworthy, negative errno otherwise
    int (*output_fence_wait)(void*,int,uint32_t,uint64_t); // verified status before absolute monotonic cutoff
};
class RocketSubmit {
public:
    RocketSubmit(int fd,Domain owner,Abi abi,RocketIo io,void* context);
    Result add_mapped_bo(Bo); // caller supplies an owned, validated and mapped BO
    Result reject_release(Id); // release accounting only, no native GEM close here
    Result begin(View,Access);
    Result end(View,Access);
    Result caps(Domain,Caps*);
    Result submit(Domain,const Job&,JobId*);
    Result wait(JobId,uint64_t absolute_deadline_ns);
    bool poisoned() const { return uncertain_; }
private:
    struct Outstanding { std::vector<uint32_t> outputs; };
    Result fault(JobId,int);
    int fd_;
    Domain owner_;
    Abi abi_;
    RocketIo io_;
    void* context_;
    bool uncertain_=false;
    bool observed_master_on_=false;
    uint64_t seq_=0;
    std::map<uint64_t,Bo> bases_;
    std::map<uint64_t,Outstanding> pending_;
    BoLedger ledger_;
};
}
