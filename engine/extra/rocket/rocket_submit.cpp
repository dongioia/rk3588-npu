// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rocket_submit.hpp"
#include <drm/rocket_accel.h>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <limits>
#include <utility>

namespace t2::npu {
namespace {
constexpr size_t legacy_bytes=offsetof(drm_rocket_job,flags);
static_assert(legacy_bytes==40 && sizeof(drm_rocket_job)==48 && offsetof(drm_rocket_job,reserved)==44);
static_assert(sizeof(drm_rocket_task)==8 && sizeof(drm_rocket_submit)==24);
constexpr Result good{Status::ok,0},invalid{Status::invalid,-EINVAL},unsupported{Status::unsupported,-ENOTSUP};
constexpr Result bad_session{Status::uncertain,-EIO};
bool same(Domain a,Domain b) {return a.id==b.id&&a.generation==b.generation;}
Result ledger_result(Status s) {
    if(s==Status::ok) return good;
    if(s==Status::busy) return {s,-EBUSY};
    return invalid;
}
int cause(int native_rc) {return native_rc<0?native_rc:-EIO;}
}

RocketSubmit::RocketSubmit(int fd,Domain owner,Abi abi,RocketIo io,void* context)
    :fd_(fd),owner_(owner),abi_(abi),io_(io),context_(context) {}

Result RocketSubmit::add_mapped_bo(Bo bo) {
    if(uncertain_)return bad_session;
    if(fd_<0 || !same(bo.id.domain,owner_) || bases_.count(bo.id.allocation))return invalid;
    if(auto s=ledger_.add(bo);s!=Status::ok)return ledger_result(s);
    bases_.emplace(bo.id.allocation,bo);return good;
}

Result RocketSubmit::reject_release(Id id) {
    if(uncertain_)return bad_session;
    if(auto s=ledger_.release(id);s!=Status::ok)return ledger_result(s);
    bases_.erase(id.allocation);return good;
}

Result RocketSubmit::begin(View v,Access access) {
    if(uncertain_)return bad_session;
    if(fd_<0||!io_.device_ioctl)return invalid;
    if(auto s=ledger_.begin_cpu(v,access);s!=Status::ok)return ledger_result(s);
    drm_rocket_prep_bo p{};p.handle=bases_.at(v.base.allocation).native_handle;
    const int rc=io_.device_ioctl(context_,fd_,DRM_IOCTL_ROCKET_PREP_BO,&p);
    if(rc) {
        ledger_.end_cpu(v,access); // caller never read or wrote the mapping
        return {Status::native_failure,cause(rc)};
    }
    return good;
}

Result RocketSubmit::end(View v,Access access) {
    if(uncertain_)return bad_session;
    if(fd_<0||!io_.device_ioctl)return invalid;
    if(auto s=ledger_.end_cpu(v,access);s!=Status::ok)return ledger_result(s);
    drm_rocket_fini_bo p{};p.handle=bases_.at(v.base.allocation).native_handle;
    const int rc=io_.device_ioctl(context_,fd_,DRM_IOCTL_ROCKET_FINI_BO,&p);
    if(rc) {
        uncertain_=true; // do not submit or reuse after failed cache finalization
        return {Status::uncertain,cause(rc)};
    }
    return good;
}

Result RocketSubmit::caps(Domain owner,Caps* caps) {
    if(uncertain_)return bad_session;
    if(fd_<0||!caps||!same(owner,owner_)||(abi_!=Abi::rocket_legacy&&abi_!=Abi::rocket_1_1))return invalid;
    const int read=(abi_==Abi::rocket_1_1&&io_.chain_master)?io_.chain_master(context_):0;
    if(observed_master_on_&&read!=1){uncertain_=true;return {Status::uncertain,read<0?read:-ESTALE};}
    observed_master_on_=read==1;
    *caps={abi_,observed_master_on_,false};return good;
}

Result RocketSubmit::fault(JobId id,int rc) {
    ledger_.finish_job(id,BoLedger::Outcome::uncertain);
    uncertain_=true;return {Status::uncertain,cause(rc)};
}

Result RocketSubmit::submit(Domain owner,const Job& job,JobId* token) {
    if(uncertain_)return bad_session;
    if(!token||!io_.device_ioctl||!io_.output_fence_wait||fd_<0||!same(owner,owner_)||
       (abi_!=Abi::rocket_1_1&&abi_!=Abi::rocket_legacy)||seq_==std::numeric_limits<uint64_t>::max()||
       !job.tasks.data||!job.tasks.size||job.tasks.size>4095||(job.chain?job.tasks.size<2:job.tasks.size!=1)||
       !job.inputs.data||!job.inputs.size||job.inputs.size>4096||!job.outputs.data||!job.outputs.size||job.outputs.size>4096)
        return invalid;
    if(job.chain) {
        if(abi_!=Abi::rocket_1_1||!io_.chain_master)return unsupported;
        const int flag=io_.chain_master(context_);
        if(flag!=1) {
            if(observed_master_on_){uncertain_=true;return {Status::uncertain,flag<0?flag:-ESTALE};}
            return unsupported;
        }
        observed_master_on_=true;
    }
    auto observed_handle=[&](View v,uint32_t& handle) {
        uint32_t address=0;
        auto i=bases_.find(v.base.allocation);
        if(i==bases_.end() || resolve_view(i->second,v,&address)!=Status::ok)return false;
        handle=i->second.native_handle;return true;
    };
    uint32_t command_handle=0;
    if(!observed_handle(job.regcmd,command_handle))return invalid;
    std::vector<uint32_t> inputs{command_handle},outputs;
    for(auto j=0u;j<job.inputs.size;++j) {
        uint32_t handle=0;
        if(!observed_handle(job.inputs.data[j],handle))return invalid;
        if(std::find(inputs.begin(),inputs.end(),handle)==inputs.end())inputs.push_back(handle);
    }
    for(auto j=0u;j<job.outputs.size;++j) {
        uint32_t handle=0;
        if(!observed_handle(job.outputs.data[j],handle)||std::find(inputs.begin(),inputs.end(),handle)!=inputs.end()||
           std::find(outputs.begin(),outputs.end(),handle)!=outputs.end())return invalid;
        outputs.push_back(handle);
    }
    std::vector<drm_rocket_task> tasks;
    for(auto i=0u;i<job.tasks.size;++i)tasks.push_back({job.tasks.data[i].iova,job.tasks.data[i].regcmd_count});
    const JobId id{owner_,++seq_};
    auto entry=pending_.emplace(id.sequence,Outstanding{std::move(outputs)}).first;
    if(auto s=ledger_.reserve_job(id,job);s!=Status::ok){pending_.erase(entry);return ledger_result(s);}
    const auto& writers=entry->second.outputs;
    drm_rocket_job one{};
    one.tasks=reinterpret_cast<uintptr_t>(tasks.data());
    one.in_bo_handles=reinterpret_cast<uintptr_t>(inputs.data());one.out_bo_handles=reinterpret_cast<uintptr_t>(writers.data());
    one.task_count=tasks.size();one.task_struct_size=sizeof(drm_rocket_task);
    one.in_bo_handle_count=inputs.size();one.out_bo_handle_count=writers.size();
    one.flags=job.chain?DRM_ROCKET_JOB_BATCHED:0;
    drm_rocket_submit wire{};wire.jobs=reinterpret_cast<uintptr_t>(&one);wire.job_count=1;
    wire.job_struct_size=abi_==Abi::rocket_1_1?sizeof(one):legacy_bytes;
    const int rc=io_.device_ioctl(context_,fd_,DRM_IOCTL_ROCKET_SUBMIT,&wire);
    if(rc)return fault(id,rc); // even EINTR is not a retry permit
    *token=id;return good;
}

Result RocketSubmit::wait(JobId id,uint64_t cutoff) {
    if(uncertain_)return bad_session;
    if(!io_.output_fence_wait||!same(id.owner,owner_))return invalid;
    auto job=pending_.find(id.sequence);if(job==pending_.end())return invalid;
    for(auto h:job->second.outputs)
        if(const int rc=io_.output_fence_wait(context_,fd_,h,cutoff);rc)return fault(id,rc);
    if(ledger_.finish_job(id,BoLedger::Outcome::all_writers_complete)!=Status::ok)return fault(id,-EPROTO);
    pending_.erase(job);return good;
}
}
