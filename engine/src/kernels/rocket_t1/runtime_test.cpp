// SPDX-License-Identifier: AGPL-3.0-or-later
#include "runtime.hpp"
#include "transport_test_io.hpp"
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

using namespace rocket_t1;

int main(int argc, char** argv) {
    assert(argc == 2);
    const char* expected = argv[1];
    if (!std::strcmp(expected, "T3")) {
        assert(Runtime::initialize().settings().mode==Mode::t3);
        ::setenv("RK_NPU_ROCKET_MODE", "T1", 1);
        assert(Runtime::initialize().settings().mode==Mode::t3);
        return 0;
    }
    if (!std::strcmp(expected, "invalid")) {
        for (int i=0;i<2;++i) {
            try { (void)Runtime::initialize(); }
            catch (const std::invalid_argument&) {
                ::setenv("RK_NPU_ROCKET_MODE", "T1", 1);
                ::setenv("RK_NPU_ROCKET_PROFILE", "0", 1);
                continue;
            }
            assert(false && "invalid environment must remain rejected");
        }
        return 0;
    }

    const bool enabled = !std::strcmp(expected, "on");
    auto runtime = Runtime::initialize();
    assert(runtime.settings().mode == Mode::t1 && runtime.settings().profile == enabled);
    ::setenv("RK_NPU_ROCKET_MODE", "T3", 1);
    ::setenv("RK_NPU_ROCKET_PROFILE", enabled ? "0" : "1", 1);
    assert(Runtime::initialize().settings().profile == enabled);

    TestIo io;
    Domain domain(io, 13);
    std::array<Bo*,3> a{}, b{}, c{};
    Program program(domain, Kind::linear);
    CallRecord setup{};
    runtime.invoke(io, {0, 42, 7, Kind::linear, CallPhase::setup}, [&](CallProbe& probe) {
        for (unsigned i=0; i<3; ++i) {
            a[i]=&domain.create(i,4096); b[i]=&domain.create(i,4096); c[i]=&domain.create(i,4096);
            const auto w=[](uint16_t tag,uint16_t reg){return uint64_t(tag)<<48|reg;};
            program.seal(i,{{{w(0x201,0x1070),w(0x201,0x1110),w(0x1001,0x4020),0,w(0x101,0x14),w(0x41,0),w(0x81,8)|(13ull<<16)},
                {{{a[i],0,64,0},{b[i],0,64,1},{c[i],0,64,2}}}}}, probe.transport());
        }
        return 0;
    }, [&](const CallRecord& row) { setup = row; });
    assert(!enabled || (setup.profile.total_ioctls() == 9 && setup.profile.translate_ns > 0));

    constexpr CallPhase phases[]{CallPhase::first_use, CallPhase::warmup, CallPhase::resident, CallPhase::resident};
    for (unsigned call=0; call<4; ++call) {
        io.ops.clear();io.jobs.clear();io.polls=io.complete=0;
        const bool retry=call==3;
        io.interrupt_info=io.interrupt_poll=retry;
        unsigned records=0;
        const auto start=io.clock;
        const int rc=runtime.invoke(io, {call+1, 42, 7, Kind::linear, phases[call]}, [&](CallProbe& probe) {
            assert(bool(probe.transport()) == enabled);
            for (unsigned i=0;i<3;++i) {
                assert(domain.begin(*a[i],Access::write,64,probe.transport())==0);
                probe.time(CpuPhase::pack,[&]{static_cast<char*>(a[i]->data())[0]=char(i+1);});
                assert(domain.end(*a[i],64,probe.transport())==0);
            }
            const int status=program.run(io.clock+500,probe.transport());
            if(status)return status;
            for (unsigned i=0;i<3;++i) {
                assert(domain.begin(*c[i],Access::read,64,probe.transport())==0);
                probe.time(CpuPhase::reduce,[&]{assert(static_cast<char*>(c[i]->data())[0]==char(i+1));});
                assert(domain.end(*c[i],64,probe.transport())==0);
            }
            return 0;
        }, [&](const CallRecord& row) {
            ++records;
            assert(row.tag.phase==phases[call] && row.tag.program_id==42);
            assert(row.profile.result==0 && row.profile.call_id==call+1 && row.profile.segments==7);
            assert(row.profile.total_ioctls()==io.ops.size());
            assert(row.profile.cap_bytes()==49152 && row.view_bytes()==768 && row.profile.logical_waits==3);
            assert(row.profile.pack_ns==3 && row.profile.reduce_ns==3 && row.profile.translate_ns==0);
            assert(row.accounted_ns()+row.residual_ns()==row.wall_ns);
            const auto& slot=row.profile.slot[0];
            assert(slot[size_t(Op::fence_info)].retries==retry);
            assert(slot[size_t(Op::wait)].retries==retry);
            row.emit(stdout);
        });
        assert(rc==0 && records==unsigned(enabled));
        assert(io.ops.size()==21u+retry && io.polls==3+retry);
        // With profiling disabled, only deadline checks sample the clock.
        assert(enabled || io.clock-start==12u+2u*retry);
    }
    unsigned errors=0;
    const auto rc=runtime.invoke(io, {5, 43, 3, Kind::pv, CallPhase::resident}, [](CallProbe&) {
        return -EIO;
    }, [&](const CallRecord& row) {
        ++errors;
        assert(row.profile.kind==Kind::pv && row.profile.segments==3 && row.profile.result==-EIO);
        assert(row.profile.total_ioctls()==0);
    });
    assert(rc==-EIO && errors==unsigned(enabled));
}
