// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef T2_RK_NPU_BO_LEDGER_HPP
#define T2_RK_NPU_BO_LEDGER_HPP
#include "rk_npu_device_ops_contract.hpp"
#include <map>
#include <tuple>

namespace t2::npu {

// Serialized by the backend's domain lock. A single registry accounts per base
// across all aliases. No callback here completes an ioctl or acquires a fence.
class BoLedger {
public:
    enum class Outcome { not_sent, all_writers_complete, uncertain };
    Status add(Bo);
    Status release(Id);
    Status begin_cpu(View,Access);
    Status end_cpu(View,Access);
    Status reserve_job(JobId,const Job&);
    Status finish_job(JobId,Outcome);

private:
    using BoKey = std::tuple<uint64_t,uint64_t,uint64_t,uint64_t>;
    using DomainKey = std::tuple<uint64_t,uint64_t>;
    using JobKey = std::tuple<uint64_t,uint64_t,uint64_t>;
    struct State {
        Bo bo;
        unsigned readers=0;
        bool writer=false,cpu=false,retired=false;
        View cpu_view{};
        Access cpu_access=Access::read;
    };
    struct Pending {
        std::map<BoKey,Access> accesses;
        bool unknown=false;
    };
    static BoKey key(Id);
    static JobKey key(JobId);
    std::map<BoKey,State> bases;
    std::map<JobKey,Pending> jobs;
    std::map<DomainKey,uint64_t> last_sequences;
};
} // namespace t2::npu
#endif
