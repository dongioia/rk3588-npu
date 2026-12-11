// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rk_npu_bo_ledger.hpp"
#include <limits>
#include <utility>

namespace t2::npu {
BoLedger::BoKey BoLedger::key(Id id) {
    return {id.domain.id,id.domain.generation,id.allocation,id.generation};
}
BoLedger::JobKey BoLedger::key(JobId id) {
    return {id.owner.id,id.owner.generation,id.sequence};
}

Status BoLedger::add(Bo bo) {
    uint32_t unused=0;
    if (resolve_view(bo,{bo.id,0,bo.capacity},&unused)!=Status::ok || bases.count(key(bo.id))) return Status::invalid;
    for (const auto& pair:bases) {
        const auto& s=pair.second;
        if (s.retired || s.bo.id.domain.id!=bo.id.domain.id || s.bo.id.domain.generation!=bo.id.domain.generation) continue;
        if (s.bo.native_handle==bo.native_handle ||
            (s.bo.iova<bo.iova+bo.capacity && bo.iova<s.bo.iova+s.bo.capacity)) return Status::invalid;
    }
    bases.emplace(key(bo.id),State{bo});
    return Status::ok;
}

Status BoLedger::release(Id id) {
    auto it=bases.find(key(id));
    if (it==bases.end() || it->second.retired) return Status::invalid;
    auto& s=it->second;
    if (s.cpu || s.writer || s.readers) return Status::busy;
    s.retired=true;
    return Status::ok;
}

Status BoLedger::begin_cpu(View view,Access access) {
    auto it=bases.find(key(view.base));
    uint32_t unused=0;
    if (it==bases.end() || it->second.retired || resolve_view(it->second.bo,view,&unused)!=Status::ok) return Status::invalid;
    auto& s=it->second;
    if (s.cpu || s.writer || (access==Access::write && s.readers)) return Status::busy;
    s.cpu=true;
    s.cpu_view=view;
    s.cpu_access=access;
    return Status::ok;
}

Status BoLedger::end_cpu(View view,Access access) {
    auto it=bases.find(key(view.base));
    if (it==bases.end() || it->second.retired) return Status::invalid;
    auto& s=it->second;
    if (!s.cpu || s.cpu_access!=access || s.cpu_view.offset!=view.offset || s.cpu_view.size!=view.size) return Status::invalid;
    s.cpu=false;
    return Status::ok;
}

Status BoLedger::reserve_job(JobId id,const Job& job) {
    DomainKey domain{id.owner.id,id.owner.generation};
    auto previous=last_sequences.find(domain);
    if (!id.sequence || (previous!=last_sequences.end() && id.sequence<=previous->second) ||
        !job.tasks.data || !job.tasks.size || job.tasks.size>4095 || (!job.chain && job.tasks.size!=1) ||
        (job.inputs.size && !job.inputs.data) || !job.outputs.data || !job.outputs.size) return Status::invalid;
    Pending pending;
    auto record=[&](View view,Access access,uint32_t& start) {
        auto k=key(view.base);
        auto it=bases.find(k);
        if (view.base.domain.id!=id.owner.id || view.base.domain.generation!=id.owner.generation ||
            it==bases.end() || it->second.retired || resolve_view(it->second.bo,view,&start)!=Status::ok) return Status::invalid;
        auto& s=it->second;
        const auto existing=pending.accesses.find(k);
        if (existing!=pending.accesses.end())
            return existing->second==Access::read && access==Access::read ? Status::ok : Status::invalid;
        if (s.cpu || s.writer || (access==Access::write && s.readers) || s.readers==std::numeric_limits<unsigned>::max())
            return Status::busy;
        pending.accesses.emplace(k,access);
        return Status::ok;
    };
    uint32_t start=0;
    auto rc=record(job.regcmd,Access::read,start);
    if (rc!=Status::ok) return rc;
    const auto begin=uint64_t(start);
    const auto end=begin+job.regcmd.size;
    uint64_t next_floor=begin;
    for (size_t i=0;i<job.tasks.size;++i) {
        const auto t=job.tasks.data[i];
        if (t.iova%16 || t.iova<next_floor || t.iova>=end || !t.regcmd_count || t.regcmd_count>131072 ||
            uint64_t(t.regcmd_count)*8>end-t.iova) return Status::invalid;
        next_floor=uint64_t(t.iova)+uint64_t(t.regcmd_count)*8;
    }
    for (size_t i=0;i<job.inputs.size;++i) {
        rc=record(job.inputs.data[i],Access::read,start);
        if (rc!=Status::ok) return rc;
    }
    for (size_t i=0;i<job.outputs.size;++i) {
        rc=record(job.outputs.data[i],Access::write,start);
        if (rc!=Status::ok) return rc;
    }
    auto sequence=last_sequences.try_emplace(domain,0).first;
    auto stored=jobs.emplace(key(id),std::move(pending));
    if (!stored.second) return Status::invalid;
    sequence->second=id.sequence;
    for (const auto& pair:stored.first->second.accesses) {
        auto& s=bases.at(pair.first);
        if (pair.second==Access::read) ++s.readers;
        else s.writer=true;
    }
    return Status::ok;
}

Status BoLedger::finish_job(JobId id,Outcome outcome) {
    auto it=jobs.find(key(id));
    if (it==jobs.end()) return Status::invalid;
    auto& job=it->second;
    if (outcome==Outcome::uncertain) {
        job.unknown=true;
        return Status::uncertain;
    }
    if (outcome==Outcome::not_sent && job.unknown) return Status::uncertain;
    for (const auto& pair:job.accesses) {
        auto& s=bases.at(pair.first);
        if (pair.second==Access::read) --s.readers;
        else s.writer=false;
    }
    jobs.erase(it);
    return Status::ok;
}
} // namespace t2::npu
