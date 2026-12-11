// SPDX-License-Identifier: AGPL-3.0-or-later
#include "stage.hpp"

#include <algorithm>
#include <cerrno>
#include <stdexcept>
#include <utility>

namespace rocket_t1 {
namespace {
void need(bool condition,const char* message) {
    if(!condition) throw std::invalid_argument(message);
}

bool valid_range(const Relocation& view) {
    return view.bo && view.extent && view.offset<=view.bo->capacity() &&
           view.extent<=view.bo->capacity()-view.offset;
}

Bodies validate_attention(Bodies& qk,const Bodies& pv) {
    // Requirement 4: each logical head stays on the same slot. Check at prepare
    // that every PV A view reads score bytes written in place by that slot's QK.
    // PV blocks can straddle adjacent QK channel tiles, so check the range union.
    for(unsigned slot=0;slot<qk.size();++slot) {
        const auto& queries=qk[slot];
        const auto& values=pv[slot];
        need(queries.empty()==values.empty(),"QK/PV active slots differ");
        if(queries.empty()) continue;
        const Bo* score=queries.front().operands[2].bo;
        std::vector<std::pair<size_t,size_t>> produced;
        for(const auto& query:queries) {
            const auto& c=query.operands[2];
            need(valid_range(c) && c.bo==score,"invalid QK score view");
            produced.emplace_back(c.offset,c.offset+c.extent);
        }
        std::sort(produced.begin(),produced.end());
        size_t merged=0;
        for(const auto& range:produced) {
            if(merged && produced[merged-1].second==range.first) {
                produced[merged-1].second=range.second;
            } else {
                need(!merged || produced[merged-1].second<range.first,"overlapping QK scores");
                produced[merged++]=range;
            }
        }
        const auto end=produced.begin()+merged;
        for(const auto& value:values) {
            const auto& a=value.operands[0];
            need(valid_range(a) && a.bo==score,"PV A is not the local QK score BO");
            const auto next=std::upper_bound(produced.begin(),end,a.offset,
                [](size_t offset,const auto& range){return offset<range.first;});
            need(next!=produced.begin() && a.offset+a.extent<=(next-1)->second,
                 "PV reads outside the QK score ranges");
        }
    }
    return std::move(qk);
}
} // namespace

Stage::Stage(Domain& d,Bodies bodies,Profile* setup):Stage(d,Kind::linear,std::move(bodies),setup) {}
Stage::Stage(Domain& d,Kind kind,Bodies bodies,Profile* setup):domain_(d),program_(d,kind),kind_(kind) {
    bool active=false;
    for(unsigned slot=0;slot<bodies.size();++slot) {
        auto& tasks=bodies[slot];
        if(tasks.empty()) continue;
        active=true;
        std::vector<Relocation> output;
        output.reserve(tasks.size());
        for(const auto& task:tasks) output.push_back(task.operands[2]);
        // Requirement 3: Program::seal validates bindings and obtains one PRIME
        // fd per writer BO. Reusing the stage doesn't export another PRIME fd.
        program_.seal(slot,std::move(tasks),setup);
        auto& writer=writers_[slot];
        writer.bo=output.front().bo;
        for(const auto& c:output) {
            // Seal checked capacity and rejected overlap. The sum is the logical
            // coverage for telemetry; PREP and FINI still cover the whole BO.
            writer.bytes+=c.extent;
            auto* data=static_cast<std::byte*>(c.bo->data())+c.offset;
            if(kind_==Kind::qk) scores_[slot].push_back({data,c.extent});
            else partials_[slot].push_back({data,c.extent});
        }
    }
    need(active,"empty stage");
}

template<class Byte>
int Stage::execute(uint64_t deadline,Consume<Byte> consume,void* arg,
                   const SegmentViews<Byte>& views,Access access,Profile* call) {
    const auto finish=[&](int rc){if(call)call->result=rc;return rc;};
    if(!consume) return finish(-EINVAL);
    // Requirement 3: run submits all active slots, exports a fresh writer fence
    // per submit, performs one logical ppoll wait per segment on this deadline,
    // and requires SYNC_IOC_FILE_INFO.status == 1 before reporting success.
    int rc=program_.run(deadline,call);
    if(rc) return finish(rc);

    unsigned acquired=0;
    const auto close_outputs=[&](int first) {
        for(unsigned slot=0;slot<writers_.size();++slot) if(acquired&(1u<<slot)) {
            auto& out=writers_[slot];
            const int end=domain_.end(*out.bo,out.bytes,call);
            if(!first && end) first=end;
        }
        return first;
    };
    // Requirement 3: PREP(C) is after retirement, never the job success test.
    // Sync is complete: each PREP/FINI covers the whole writer BO. Do not expose
    // any part to the consumer until every active slot has passed PREP(C).
    for(unsigned slot=0;slot<writers_.size();++slot) {
        auto& out=writers_[slot];
        if(!out.bo) continue;
        rc=domain_.begin(*out.bo,access,out.bytes,call);
        if(rc) return finish(close_outputs(rc));
        acquired|=1u<<slot;
    }
    try {
        rc=consume(arg,views);
    } catch(...) {
        (void)finish(close_outputs(-ECANCELED));
        throw;
    }
    return finish(close_outputs(rc));
}

int Stage::run(uint64_t deadline,Consume<const std::byte> reduce,void* arg,Profile* p) {
    return execute(deadline,reduce,arg,partials_,Access::read,p);
}

int Stage::retire(uint64_t deadline,Profile* p) {
    return program_.run(deadline,p);
}
int Stage::run_threaded(uint64_t deadline,Profile* p,const Domain::SlotWork& prepare,
                        Consume<const std::byte> ordered,void* arg){
    std::array<bool,3> held{};
    int rc=program_.threaded_run(deadline,p,prepare,[&](unsigned i,Profile* local){
        const auto& out=writers_[i];
        const int status=domain_.begin(*out.bo,Access::read,out.bytes,local);
        held[i]=!status;
        return status;
    });
    if(!rc){
        try { rc=ordered(arg,partials_); }
        catch (...) { rc=-EIO; }
    }
    unsigned mask=0;
    for(unsigned i=0;i<3;++i)if(held[i])mask|=1u<<i;
    const int end=domain_.dispatch(mask,p,[&](unsigned i,Profile* local){
        const auto& out=writers_[i];
        return domain_.end(*out.bo,out.bytes,local);
    });
    return rc?rc:end;
}

int Stage::visit_threaded(uint64_t deadline,Profile* p,const Domain::SlotWork& prepare,
                          Access access,const Domain::SlotWork& visit){
    return program_.threaded_run(deadline,p,prepare,[&](unsigned i,Profile* local){
        const auto& w=writers_[i];
        if(int e=domain_.begin(*w.bo,access,w.bytes,local))return e;
        int status=0;
        try { status=visit(i,local); } catch (...) { status=-EIO; }
        const int end=domain_.end(*w.bo,w.bytes,local);
        return status?status:end;
    });
}

AttentionStages::AttentionStages(Domain& d,Bodies qk,Bodies pv,Profile* qk_setup,Profile* pv_setup)
    :qk_(d,Kind::qk,validate_attention(qk,pv),qk_setup),pv_(d,Kind::pv,std::move(pv),pv_setup) {}

int AttentionStages::run(uint64_t deadline,Consume<std::byte> softmax,Consume<const std::byte> finish,
                         void* arg,Profile* qk_call,Profile* pv_call) {
    if(!softmax || !finish || (qk_call && qk_call==pv_call)) return -EINVAL;
    const int rc=run_qk(deadline,softmax,arg,qk_call);
    return rc?rc:run_pv(finish,arg,pv_call);
}

int AttentionStages::run_qk(uint64_t deadline,Consume<std::byte> softmax,void* arg,Profile* call){
    if(running_ || pv_deadline_)return -EBUSY;
    if(!deadline || !softmax)return -EINVAL;
    running_=true;
    struct Reset { bool& running; ~Reset(){running=false;} } reset{running_};
    // Requirement 4: QK retires like linear. PREP(score), original in-place CPU
    // softmax, then FINI(score) publish the probabilities before any PV submit.
    // Access::write permits mutation; the r2 PREP ioctl also makes reads visible.
    const int rc=qk_.execute(deadline,softmax,arg,qk_.scores_,Access::write,call);
    if(!rc)pv_deadline_=deadline;
    return rc;
}

int AttentionStages::run_pv(Consume<const std::byte> finish,void* arg,Profile* call){
    if(running_ || !pv_deadline_)return -EINVAL;
    const auto deadline=pv_deadline_;pv_deadline_=0;
    running_=true;
    struct Reset { bool& running; ~Reset(){running=false;} } reset{running_};
    // Requirement 4: PV uses the same r2 completion and full PREP/FINI. Its
    // original reduction consumes the local read-only partials in caller order.
    return pv_.run(deadline,finish,arg,call);
}
int AttentionStages::run_qk_threaded(uint64_t deadline,Profile* p,
    const Domain::SlotWork& prepare,const Domain::SlotWork& softmax){
    if(running_ || pv_deadline_ || !deadline)return -EINVAL;
    const int rc=qk_.visit_threaded(deadline,p,prepare,Access::write,softmax);
    if(!rc)pv_deadline_=deadline;
    return rc;
}
int AttentionStages::run_pv_threaded(Profile* p,const Domain::SlotWork& finish){
    if(running_ || !pv_deadline_)return -EINVAL;
    const auto deadline=std::exchange(pv_deadline_,0);
    return pv_.visit_threaded(deadline,p,{},Access::read,finish);
}
} // namespace rocket_t1
