// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "transport.hpp"
#include <cerrno>
#include <exception>
#include <system_error>
#include <time.h>
#include <utility>

namespace rocket_t1 {
enum class CallPhase { setup, first_use, warmup, resident };
enum class CpuPhase { pack, reduce, shadow_input, shadow_output, output_access };

struct CallTag {
    uint64_t call_id, program_id;
    unsigned mask;
    Kind kind;
    CallPhase phase;
};

struct CallRecord {
    CallTag tag{};
    Profile profile{};
    uint64_t wall_ns=0, cpu_ns=0, shadow_input_ns=0, shadow_output_ns=0, output_access_ns=0;
    bool wall_valid=false, cpu_valid=false;

    uint64_t view_bytes() const noexcept {
        uint64_t bytes=0;
        for (const auto& s:profile.slot) bytes+=s[size_t(Op::prep)].view+s[size_t(Op::fini)].view;
        return bytes;
    }
    uint64_t accounted_ns() const noexcept {
        uint64_t ns=profile.pack_ns+profile.reduce_ns+profile.translate_ns+
                    shadow_input_ns+shadow_output_ns+output_access_ns;
        for (const auto& s:profile.slot) for (const auto& op:s) ns+=op.ns;
        return ns;
    }
    uint64_t residual_ns() const noexcept {
        const auto accounted=accounted_ns();
        return profile.mode==Mode::t1 && wall_valid && accounted<=wall_ns ? wall_ns-accounted : 0;
    }
    void emit(FILE* fp) const {
        constexpr const char* phases[]{"setup","first_use","warmup","resident"};
        const auto u=[](uint64_t x){return static_cast<unsigned long long>(x);};
        // Serialize outside the measured bracket; keep the line intact across callers.
        ::flockfile(fp);
        std::fprintf(fp,"rocket_record phase=%s program=%llu sync_view=%llu timing_valid=%d cpu_valid=%d wall_us=%.3f cpu_us=%.3f shadow_input_us=%.3f shadow_output_us=%.3f output_access_us=%.3f residual_us=%.3f ",
            phases[size_t(tag.phase)],u(tag.program_id),u(view_bytes()),wall_valid && (profile.mode==Mode::t3 || accounted_ns()<=wall_ns),cpu_valid,
            wall_ns/1000.,cpu_ns/1000.,shadow_input_ns/1000.,shadow_output_ns/1000.,output_access_ns/1000.,residual_ns()/1000.);
        profile.emit(fp);
        ::funlockfile(fp);
    }
};

namespace detail {
inline bool interval(uint64_t start,uint64_t end,uint64_t& ns) noexcept {
    if (end==UINT64_MAX || end<start) return false;
    ns=end-start;
    return true;
}
inline uint64_t process_cpu_ns() noexcept {
    timespec t{};
    if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)<0 || t.tv_sec<0 ||
        uint64_t(t.tv_sec)>=UINT64_MAX/1000000000u) return UINT64_MAX;
    return uint64_t(t.tv_sec)*1000000000u+uint64_t(t.tv_nsec);
}
}

class Runtime;
template<class F> void time_slot(Io& io,Profile* p,uint64_t Profile::*field,F&& work){
    if(!p){work();return;}
    const auto start=io.now();
    work();
    uint64_t ns;
    if(detail::interval(start,io.now(),ns))p->*field+=ns;
}
class CallProbe {
    friend class Runtime;
    Io* io_;
    CallRecord* row_;
    CallProbe(Io* io,CallRecord* row) : io_(io), row_(row) {}
public:
    CallProbe(const CallProbe&)=delete;
    CallProbe& operator=(const CallProbe&)=delete;
    Profile* transport() const noexcept { return row_ ? &row_->profile : nullptr; }

    // CPU-only, nonnested spans. Do not wrap PREP/FINI or Program::run;
    // their phases are measured by the transport using transport().
    template<class F> void time(CpuPhase phase,F&& fn) {
        if (!row_) { std::forward<F>(fn)(); return; }
        const auto start=io_->now();
        std::forward<F>(fn)();
        uint64_t ns;
        if (!detail::interval(start,io_->now(),ns)) return;
        switch (phase) {
        case CpuPhase::pack: row_->profile.pack_ns+=ns; break;
        case CpuPhase::reduce: row_->profile.reduce_ns+=ns; break;
        case CpuPhase::shadow_input: row_->shadow_input_ns+=ns; break;
        case CpuPhase::shadow_output: row_->shadow_output_ns+=ns; break;
        case CpuPhase::output_access: row_->output_access_ns+=ns; break;
        }
    }
};

class Runtime {
    const Settings settings_;
    explicit Runtime(Settings settings) : settings_(settings) {}
public:
    // Call at backend startup, before creating any domains. Freeze even
    // failed parsing; changing the environment later cannot select a path.
    static Runtime initialize() {
        struct Snapshot { Settings settings; std::exception_ptr error; };
        static const Snapshot snapshot=[]() -> Snapshot {
            try { return {Settings::from_env(),{}}; }
            catch (...) { return {{},std::current_exception()}; }
        }();
        if (snapshot.error) std::rethrow_exception(snapshot.error);
        return Runtime(snapshot.settings);
    }
    Settings settings() const noexcept { return settings_; }

    // One record brackets CPU leases, packing, submit/wait and reduction.
    // Work returns the final status (including CPU access failures). Sink
    // consumes or copies the fixed record synchronously after measurement.
    template<class Work,class Sink> int invoke(Io& io,CallTag tag,Work&& work,Sink&& sink) const {
        if (!settings_.profile) {
            CallProbe probe(nullptr,nullptr);
            return std::forward<Work>(work)(probe);
        }
        return collect(io,tag,std::forward<Work>(work),std::forward<Sink>(sink));
    }
private:
    template<class Work,class Sink> int collect(Io& io,CallTag tag,Work&& work,Sink&& sink) const {
        CallRecord row{};
        row.tag=tag;
        row.profile.mode=settings_.mode;
        CallProbe probe(&io,&row);
        const auto cpu=detail::process_cpu_ns();
        const auto start=io.now();
        const int rc=std::forward<Work>(work)(probe);
        row.wall_valid=detail::interval(start,io.now(),row.wall_ns);
        row.cpu_valid=detail::interval(cpu,detail::process_cpu_ns(),row.cpu_ns);
        row.profile.call_id=tag.call_id;
        row.profile.kind=tag.kind;
        // Preserve planned slots on failures before Program::run, and any
        // extra slots that the caller actually touched or submitted.
        row.profile.segments|=tag.mask;
        for (unsigned s=0;s<row.profile.slot.size();++s)
            for (const auto& op:row.profile.slot[s]) if (op.attempts) row.profile.segments|=1u<<s;
        row.profile.result=rc;
        std::forward<Sink>(sink)(row);
        return rc;
    }
};
}
