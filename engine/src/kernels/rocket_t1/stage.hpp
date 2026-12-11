// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "transport.hpp"
#include <cstddef>

namespace rocket_t1 {

using Bodies = std::array<std::vector<Body>,3>;

template<class Byte> struct ByteView {
    Byte* data;
    size_t bytes;
};
template<class Byte> using SegmentViews = std::array<std::vector<ByteView<Byte>>,3>;
template<class Byte> using Consume = int (*)(void*,const SegmentViews<Byte>&);

// Domain outlives the prepared stage. Only its T1 owner may invoke it.
// Inputs are produced directly in their native BO views under Domain::begin/end
// before run(). The caller must not access or retain result views outside Consume.
// The consumer supplies existing arithmetic and chooses the original logical
// reduction order using the slot/task indices; this layer never reorders math.
class Stage {
    friend class AttentionStages;
    Domain& domain_;
    Program program_;
    Kind kind_;
    struct Writer { Bo* bo=nullptr; size_t bytes=0; };
    std::array<Writer,3> writers_{};
    SegmentViews<const std::byte> partials_;
    SegmentViews<std::byte> scores_;

    Stage(Domain&,Kind,Bodies,Profile*);
    template<class Byte>
    int execute(uint64_t,Consume<Byte>,void*,const SegmentViews<Byte>&,Access,Profile*);
public:
    Stage(Domain&,Bodies,Profile* setup=nullptr);
    int run(uint64_t deadline,Consume<const std::byte> reduce,void* arg,Profile* call=nullptr);
    int run_threaded(uint64_t,Profile*,const Domain::SlotWork& prepare,
                     Consume<const std::byte> ordered,void*);
    int visit_threaded(uint64_t,Profile*,const Domain::SlotWork& prepare,
                       Access,const Domain::SlotWork& visit);
    const auto& partials(unsigned slot) const { return partials_[slot]; }
    // Multi-wave linears can retire an earlier wave before opening its C lease.
    int retire(uint64_t deadline,Profile* call=nullptr);
    int retire_threaded(uint64_t deadline,Profile* p,const Domain::SlotWork& prepare) {
        return program_.threaded_run(deadline,p,prepare,{});
    }
};

// Prepared pair for the admitted CPU-softmax path only. The caller supplies
// validated native bodies (not LUT, fused mask or RDMA commands) and the
// original packers, softmax and PV reduction. No copy or arithmetic lives here.
class AttentionStages {
    Stage qk_, pv_;
    bool running_=false;
    uint64_t pv_deadline_=0;
public:
    AttentionStages(Domain&,Bodies qk,Bodies pv,Profile* qk_setup=nullptr,Profile* pv_setup=nullptr);
    int run(uint64_t deadline,Consume<std::byte> softmax,Consume<const std::byte> finish,
            void* arg,Profile* qk_call=nullptr,Profile* pv_call=nullptr);
    int run_qk(uint64_t deadline,Consume<std::byte> softmax,void* arg,Profile* call);
    int run_pv(Consume<const std::byte> finish,void* arg,Profile* call);
    int run_qk_threaded(uint64_t,Profile*,const Domain::SlotWork& prepare,
                        const Domain::SlotWork& softmax);
    int run_pv_threaded(Profile*,const Domain::SlotWork& finish);
    const auto& scores(unsigned slot) const { return qk_.scores_[slot]; }
    const auto& partials(unsigned slot) const { return pv_.partials_[slot]; }
};

} // namespace rocket_t1
