// SPDX-License-Identifier: AGPL-3.0-or-later
#include "stage.hpp"
#include "transport_fixture.hpp"
#include <type_traits>

using namespace rocket_t1;
static_assert(std::is_same_v<decltype(ByteView<const std::byte>::data),const std::byte*>);
static_assert(std::is_same_v<decltype(ByteView<std::byte>::data),std::byte*>);
static_assert(!std::is_move_constructible_v<AttentionStages>);

namespace {
void reset_stage(TestIo& io) {
    io.jobs.clear(); io.wire_addresses={}; io.polls=io.complete=0;
}
struct Call {
    TestIo& io;
    std::array<Bo*,3> score, partial;
    unsigned qk=0, pv=0;
};
int scores(void* arg,const SegmentViews<std::byte>& v) {
    auto& c=*static_cast<Call*>(arg);
    assert(c.io.complete==3 && c.io.polls==3 && c.io.fence.empty());
    for(unsigned s=0;s<v.size();++s) {
        assert(v[s].size()==1 && v[s][0].bytes==64 && v[s][0].data==c.score[s]->data());
        assert(v[s][0].data[0]==std::byte(s+1));
        v[s][0].data[0]=std::byte(s+10); // Sentinel, not an emulated softmax.
    }
    ++c.qk; reset_stage(c.io);
    return 0;
}
int partials(void* arg,const SegmentViews<const std::byte>& v) {
    auto& c=*static_cast<Call*>(arg);
    assert(c.io.complete==3 && c.io.polls==3 && c.io.fence.empty());
    for(unsigned s=0;s<v.size();++s) {
        assert(v[s].size()==1 && v[s][0].bytes==64 && v[s][0].data==c.partial[s]->data());
        assert(v[s][0].data[0]==std::byte(s+1));
    }
    ++c.pv;
    return 0;
}
Body matmul(Bo& a,Bo& b,Bo& c) {
    const auto w=[](uint16_t tag,uint16_t reg){return uint64_t(tag)<<48|reg;};
    return {{w(0x201,0x1070),w(0x201,0x1110),w(0x1001,0x4020),0,
             w(0x101,0x14),w(0x41,0),w(0x81,8)|(13ull<<16)},
            {{{&a,0,64,0},{&b,0,64,1},{&c,0,64,2}}}};
}
void attention_completion() {
    TestIo io;
    {
        Domain d(io,13); // Existing fixture expects DRM fds 49..51.
        Bodies qk{},pv{};
        Call c{io,{},{}};
        for(unsigned s=0;s<qk.size();++s) {
            auto& q=d.create(s,4096); auto& k=d.create(s,4096); auto& v=d.create(s,4096);
            c.score[s]=&d.create(s,4096); c.partial[s]=&d.create(s,4096);
            qk[s].push_back(matmul(q,k,*c.score[s]));
            pv[s].push_back(matmul(*c.score[s],v,*c.partial[s]));
        }
        AttentionStages pair(d,std::move(qk),std::move(pv));
        assert(io.prime.size()==6);
        std::vector<unsigned long> retire(3,DRM_IOCTL_ROCKET_SUBMIT);
        for(int n=0;n<3;++n) {
            retire.push_back(DMA_BUF_IOCTL_EXPORT_SYNC_FILE);
            retire.push_back(SYNC_IOC_FILE_INFO);
        }
        auto stage=retire;
        stage.insert(stage.end(),3,DRM_IOCTL_ROCKET_PREP_BO);
        stage.insert(stage.end(),3,DRM_IOCTL_ROCKET_FINI_BO);
        auto both=stage; both.insert(both.end(),stage.begin(),stage.end());
        for(unsigned n=1;n<=2;++n) {
            io.ops.clear(); reset_stage(io);
            Profile qk_call{}, pv_call{};
            assert(pair.run(io.clock+500,scores,partials,&c,&qk_call,&pv_call)==0);
            assert(io.ops==both && io.prime.size()==6);
            assert(qk_call.kind==Kind::qk && pv_call.kind==Kind::pv);
            assert(qk_call.logical_waits==3 && pv_call.logical_waits==3);
            assert(c.qk==n && c.pv==n);
        }
        io.ops.clear(); reset_stage(io); io.fence_status=-EIO;
        assert(pair.run(io.clock+500,scores,partials,&c)==-EIO);
        assert(io.ops==retire && c.qk==2 && c.pv==2 && io.polls==3 && io.fence.empty());
    }
    assert(io.prime.empty() && io.pages.empty());
    std::puts("PASS: existing r2 fixture, QK/PV retirement, full PREP/FINI, persistent PRIME and failed QK suppresses both consumers and PV");
}
}

int main() {
    // No open or fixture: malformed programs must fail before accessing a device.
    auto io=linux_io("/no-device-for-stage-contract-test");
    Domain domain(*io,0);
    auto rejects=[](auto create) {
        try {create();} catch(const std::invalid_argument&) {return true;}
        return false;
    };
    assert(rejects([&]{ Stage linear(domain,{}); }));
    assert(rejects([&]{ AttentionStages both(domain,{},{}); }));
    Bodies qk{}, pv{};
    qk[0].emplace_back();
    pv[1].emplace_back();
    assert(rejects([&]{ AttentionStages mismatched(domain,qk,pv); }));
    pv[0].emplace_back();
    pv[1].clear();
    assert(rejects([&]{ AttentionStages unbound(domain,qk,pv); }));
    std::puts("PASS: empty, mismatched and unbound stages rejected without opening a device");
    attention_completion();
}
