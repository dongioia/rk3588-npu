// SPDX-License-Identifier: AGPL-3.0-or-later
#include "runtime.hpp"
#include "stage.hpp"
#include "s02_linear.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <tuple>

namespace s02 {
const char* runtime_mode(){
    return rocket_t1::Runtime::initialize().settings().mode==rocket_t1::Mode::t3?"T3":"T1";
}
int initialize_runtime() noexcept {
    try {
        (void)rocket_t1::Runtime::initialize();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"S02_SELECT_ERROR %s\n",e.what());
        return -1;
    }
}

namespace {
using namespace rocket_t1;
struct Linear {
    std::array<Bo*,3> activations{};
    std::array<size_t,3> a_bytes{};
    std::array<Bo*,3> outputs{};
    std::array<size_t,3> c_bytes{};
    std::array<std::vector<size_t>,3> c_offsets;
    std::unique_ptr<Stage> stage;
    std::array<std::vector<const std::byte*>,3> partials;
    uint64_t uses=0;
    uint64_t plan_id=0;
    unsigned mask=0;
    const std::byte* weights=nullptr;
    size_t weight_bytes=0;
    std::array<LinearPartials,3> worker_views;
};
struct EngineDomain {
    Domain native;
    std::map<std::tuple<unsigned,unsigned,const void*,uint64_t>,Linear> linears;
    EngineDomain(Io& io,unsigned id,Mode mode):native(io,id,mode) {}
};
struct Engine {
    Runtime runtime=Runtime::initialize();
    std::unique_ptr<Io> io;
    std::map<unsigned,EngineDomain> domains;
    uint64_t call=0;
    bool failed=false;
    explicit Engine(const char* path):io(linux_io(path)) {}
};
thread_local std::unique_ptr<Engine> engine;
void require(bool ok) { if(!ok) throw std::invalid_argument("T1 linear operand geometry"); }
uint32_t size32(size_t n) { require(n && n<=UINT32_MAX-4095); return uint32_t(n); }
void emit(const CallRecord& record) { record.emit(stderr); }

int prepare(EngineDomain& session,const NativeCall& call,const NativeKey& key,
            Linear& linear,CallProbe& probe) {
    linear.plan_id=call.plan_id;
    linear.mask=key.mask;
    linear.weights=call.weights;
    linear.weight_bytes=call.weight_bytes;
    LinearNativeTasks tasks;
    int rc=call.build(call.state,tasks);
    if (rc) return rc;
    Bodies bodies;
    auto& domain=session.native;
    for(unsigned slot=0;slot<3;++slot) {
        const auto& segment=tasks[slot];
        require(bool(key.mask&(1u<<slot))==!segment.empty());
        if(segment.empty()) continue;
        std::map<size_t,std::pair<size_t,size_t>> weights; // source -> (extent, local)
        size_t a=0,b=0,c=0;
        for(const auto& t:segment) {
            require(t.a_offset<=UINT32_MAX && t.a_bytes<=UINT32_MAX-t.a_offset &&
                    t.b_offset<=call.weight_bytes && t.b_bytes<=call.weight_bytes-t.b_offset &&
                    t.b_bytes && t.c_bytes && !(t.b_bytes%16) && !(t.c_bytes%16) &&
                    t.c_bytes<=UINT32_MAX-c);
            a=std::max(a,t.a_offset+t.a_bytes);
            const auto next=weights.lower_bound(t.b_offset);
            if(next==weights.end() || next->first!=t.b_offset) {
                require((next==weights.end() || t.b_bytes<=next->first-t.b_offset) &&
                        (next==weights.begin() || std::prev(next)->second.first<=t.b_offset-std::prev(next)->first) &&
                        t.b_bytes<=UINT32_MAX-b);
                weights.emplace_hint(next,t.b_offset,std::make_pair(t.b_bytes,b)); b+=t.b_bytes;
            } else require(next->second.first==t.b_bytes);
            c+=t.c_bytes;
        }
        auto& aa=domain.create(slot,size32(a));
        auto& bb=domain.create(slot,size32(b));
        auto& cc=domain.create(slot,size32(c));
        linear.activations[slot]=&aa;
        linear.a_bytes[slot]=a;
        linear.outputs[slot]=&cc;
        linear.c_bytes[slot]=c;
        rc=domain.begin(bb,Access::write,b,probe.transport());
        if(rc) return rc;
        probe.time(CpuPhase::pack,[&]{
            for(const auto& [from,span]:weights)
                std::memcpy(static_cast<std::byte*>(bb.data())+span.second,call.weights+from,span.first);
        });
        rc=domain.end(bb,b,probe.transport());
        if(rc) return rc;
        c=0;
        for(auto& t:tasks[slot]) {
            linear.c_offsets[slot].push_back(c);
            bodies[slot].push_back({std::move(t.words),{{
                {&aa,t.a_offset,t.a_bytes,t.registers[0]},
                {&bb,weights.at(t.b_offset).second,t.b_bytes,t.registers[1]},
                {&cc,c,t.c_bytes,t.registers[2]}}}});
            c+=t.c_bytes;
        }
        linear.partials[slot].resize(segment.size());
        if(domain.threaded() && call.slotwise_reduce)
            linear.worker_views[slot][slot].reserve(segment.size());
    }
    linear.stage=std::make_unique<Stage>(domain,std::move(bodies),probe.transport());
    return 0;
}
}

int start_native(const char* path) {
    if(engine || !path) return -EINVAL;
    try { engine=std::make_unique<Engine>(path); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr,"S02 native setup: %s\n",e.what()); return -EINVAL; }
}
void close_native() noexcept { engine.reset(); }

int native_linear(const NativeKey& key,const NativeCall& call,uint64_t deadline) {
    if(!engine || engine->failed) return -EIO;
    auto& e=*engine;
    try {
        auto& domain=e.domains.try_emplace(key.domain,*e.io,key.domain,e.runtime.settings().mode).first->second;
        require(call.deferred_groups<=key.group);
        const auto cache_key=std::make_tuple(key.ordinal,key.group,key.workspace,key.weight_iova);
        auto it=domain.linears.find(cache_key);
        if(it==domain.linears.end()) {
            Linear linear;
            const int rc=e.runtime.invoke(*e.io,{++e.call,key.ordinal,key.mask,Kind::linear,CallPhase::setup},
                [&](CallProbe& p){return prepare(domain,call,key,linear,p);},emit);
            if(rc) { e.failed=true; return rc; }
            it=domain.linears.emplace(cache_key,std::move(linear)).first;
        }
        auto& linear=it->second;
        require(linear.plan_id==call.plan_id && linear.mask==key.mask &&
                linear.weights==call.weights && linear.weight_bytes==call.weight_bytes);
        const auto phase=linear.uses++ ? CallPhase::resident : CallPhase::first_use;
        const int rc=e.runtime.invoke(*e.io,{++e.call,key.ordinal,key.mask,Kind::linear,phase},[&](CallProbe& probe) {
            if(call.prepare_input){
                int rc=0;
                probe.time(CpuPhase::pack,[&]{rc=call.prepare_input(call.state);});
                if(rc)return rc;
            }
            const auto prepare_slot=[&](unsigned slot,Profile* profile){
                auto* a=linear.activations[slot];
                if(!a)return 0;
                const auto len=linear.a_bytes[slot];
                const int begin=domain.native.begin(*a,Access::write,len,profile);
                if(begin) return begin;
                int pack=0;
                try { time_slot(*e.io,profile,&Profile::pack_ns,[&]{pack=call.pack(call.state,static_cast<std::byte*>(a->data()),len,slot);}); }
                catch (...) { (void)domain.native.end(*a,len,profile); throw; }
                const int end=domain.native.end(*a,len,profile);
                return pack ? pack : end;
            };
            if(!domain.native.threaded())for(unsigned slot=0;slot<3;++slot){
                if(int rc=prepare_slot(slot,probe.transport()))return rc;
            }
            if(!call.reduce && !call.reduce_groups) return domain.native.threaded()?
                linear.stage->retire_threaded(deadline,probe.transport(),prepare_slot):
                linear.stage->retire(deadline,probe.transport());
            struct Reduction {
                const NativeCall& call; Linear& linear; Io& io;
                EngineDomain& domain; const NativeKey& key;
                int reduce_all(Profile* profile,const LinearPartials& partials,int only=-1) {
                    const auto count=call.deferred_groups;
                    std::vector<LinearPartials> groups(count+1);
                    std::vector<std::tuple<Bo*,size_t>> held;
                    held.reserve(size_t(count)*3);
                    const auto close=[&](int rc) {
                        for(auto it=held.rbegin();it!=held.rend();++it) {
                            const int end=domain.native.end(*std::get<0>(*it),std::get<1>(*it),profile);
                            if(!rc) rc=end;
                        }
                        return rc;
                    };
                    try {
                        groups.back()=partials;
                        for(unsigned i=0;i<count;++i) {
                            const auto cache=std::make_tuple(key.ordinal,key.group-count+i,key.workspace,key.weight_iova);
                            auto& prev=domain.linears.at(cache);
                            require(prev.uses==linear.uses);
                            for(unsigned slot=0;slot<3;++slot) if(only<0 || unsigned(only)==slot) if(auto* bo=prev.outputs[slot]) {
                                const auto bytes=prev.c_bytes[slot];
                                const auto access=i==0 && count>1 ? Access::write : Access::read;
                                const int rc=domain.native.begin(*bo,access,bytes,profile);
                                if(rc) return close(rc);
                                held.emplace_back(bo,bytes);
                                for(auto off:prev.c_offsets[slot]) groups[i][slot].push_back(
                                    static_cast<const std::byte*>(bo->data())+off);
                            }
                        }
                        int rc;
                        time_slot(io,profile,&Profile::reduce_ns,[&]{rc=call.reduce_groups(call.state,groups,only);});
                        return close(rc);
                    } catch(...) { (void)close(-ECANCELED); throw; }
                }
                Profile* ordered_profile;
            } reduction{call,linear,*e.io,domain,key,probe.transport()};
            if(domain.native.threaded() && call.slotwise_reduce) return linear.stage->visit_threaded(
                deadline,probe.transport(),prepare_slot,Access::read,[&](unsigned s,Profile* local){
                    auto& partials=linear.worker_views[s];
                    struct Reset {
                        std::vector<const std::byte*>& views;
                        ~Reset(){views.clear();}
                    } reset{partials[s]};
                    for(const auto& view:linear.stage->partials(s))partials[s].push_back(view.data);
                    if(call.reduce_groups)return reduction.reduce_all(local,partials,int(s));
                    int rc=0;
                    time_slot(*e.io,local,&Profile::reduce_ns,[&]{rc=call.reduce(call.state,partials,int(s));});
                    return rc;
                });
            const auto consume=[](void* opaque,const SegmentViews<const std::byte>& views){
                auto& r=*static_cast<Reduction*>(opaque);
                for(unsigned s=0;s<3;++s) for(size_t i=0;i<views[s].size();++i)
                    r.linear.partials[s][i]=views[s][i].data;
                struct Clear {
                    Linear& linear;
                    ~Clear(){for(auto& v:linear.partials) std::fill(v.begin(),v.end(),nullptr);}
                } clear{r.linear};
                if(r.call.reduce_groups) return r.reduce_all(r.ordered_profile,r.linear.partials);
                int out=0;
                time_slot(r.io,r.ordered_profile,&Profile::reduce_ns,[&]{out=r.call.reduce(r.call.state,r.linear.partials,-1);});
                return out;
            };
            return domain.native.threaded()?
                linear.stage->run_threaded(deadline,probe.transport(),prepare_slot,consume,&reduction):
                linear.stage->run(deadline,consume,&reduction,probe.transport());
        },emit);
        if(rc) e.failed=true;
        return rc;
    } catch(const std::exception& x) {
        e.failed=true;
        std::fprintf(stderr,"S02 native linear: %s\n",x.what());
        return -EIO;
    }
}
}
