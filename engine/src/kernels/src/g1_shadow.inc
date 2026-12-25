// SPDX-License-Identifier: AGPL-3.0-or-later
// Private forward transport. The integrated launcher must supply the guarded deadline.
namespace {
constexpr sequence::Strategy frozen_order[] = {
#include "v812_strategy.inc"
};
static_assert(sizeof(frozen_order)/sizeof(*frozen_order)==153);
constexpr sequence::Strategy prefill_order[] = {
#include "v10_strategy_m128.inc"
};
static_assert(sizeof(prefill_order)/sizeof(*prefill_order)==152);
thread_local struct {
    bool enabled=false, token=false, linear=false, fixture=true;
    bool prefill=false;
    int action=0;
    sequence::Strategy active{};
    size_t next=0;
    std::vector<int32_t> partial;
    sequence::Check check{&partial,true};
} shadow;
size_t shadow_count(){return shadow.action==3?1:(shadow.prefill?152:153);}
// Output head with 4-bit weights when RK_HEAD_CANDIDATES selects the two-pass head (engine: npu/two_pass_head.rs).
constexpr sequence::Strategy two_pass={152, 4, 2560, 248320, 1280, 4096, 7, 13, 2, 4, 240, 0, 500, 1, 0};
bool two_pass_head(){static const bool on=[]{const char* v=std::getenv("RK_HEAD_CANDIDATES");return v&&std::atoi(v)>0;}();return on;}
const sequence::Strategy& shadow_strategy(){
    if(shadow.linear)return shadow.active;
    if(shadow.prefill)return prefill_order[shadow.next];
    const size_t at=shadow.action==3?152:shadow.next;
    return at==152&&two_pass_head()?two_pass:frozen_order[at];
}
}

extern "C" int rk_npu_v8_12_shadow_open(const char* device,uint64_t deadline,int quiet) {
    if (shadow.enabled) return -1;
    shadow.fixture=!device;
    const auto now=call_profile::now();
    // Every NPU wait has its own timeout. This only bounds the whole session: at most seven days.
    if (!shadow.fixture && (deadline<=now || deadline-now>7ULL*24*3600*1000000000)) return -1;
    sequence::configure(device,shadow.fixture?now+1800ULL*1000000000:deadline,shadow.fixture);
    sequence::gqa_quiet=quiet;
    sequence::gqa_submit_count=sequence::gqa_stage_count=0;
    // N4G scopes CPU7 to each submit; engine affinity remains unchanged.
    if (!shadow.fixture && !sequence::n4g_port()) sequence::cpu7();
    shadow.enabled=true;
    return 0;
}
extern "C" int rk_npu_v8_12_shadow_token(int action) {
    if (!shadow.enabled || shadow.linear) return -1;
    if ((action==1 || action==2 || action==3 || action==4 || action==128) && !shadow.token) {
        if(action==128){
            const auto* enabled=std::getenv("V10_PREFILL_ROCKET");
            const auto* n4g=std::getenv("N4G_TARGET_FIXTURE");
            if((shadow.fixture && (!n4g || std::strcmp(n4g,"1"))) || !enabled || std::strcmp(enabled,"1"))return -1;
        }
        shadow.prefill=action==128;shadow.action=action;shadow.token=true;shadow.next=0;
        if(action==1 && sequence::n4::on){
            namespace n4=sequence::n4;
            n4::acc={};n4::token=true;
            n4::tok_cpu0=call_profile::now(CLOCK_PROCESS_CPUTIME_ID);n4::tok_thr0=call_profile::now(CLOCK_THREAD_CPUTIME_ID);
            n4::tok_t0=call_profile::now();
        }
        return 0;
    }
    if (action==0 && shadow.token) {
        if(sequence::n4::token){
            namespace n4=sequence::n4;
            const auto t1=call_profile::now();
            const auto thr=call_profile::now(CLOCK_THREAD_CPUTIME_ID)-n4::tok_thr0;
            const auto cpu=call_profile::now(CLOCK_PROCESS_CPUTIME_ID)-n4::tok_cpu0;
            n4::toks.push_back({n4::tok_t0,t1,cpu,thr,n4::acc});n4::token=false;
        }
        shadow.token=false;return shadow.next==shadow_count()?0:-1;
    }
    return -1;
}
extern "C" int rk_npu_v8_12_shadow_tile(int bits,int k,int n,int domain,int fused) {
    if (!shadow.token || shadow.linear || shadow.next>=shadow_count()) return -1;
    const auto& s=shadow_strategy();
    if (s.ordinal!=(shadow.action==3?152:int(shadow.next)+(shadow.prefill?1000:0)) || bits!=s.bits || k!=s.k || n!=s.n || domain!=s.domain || fused!=s.fused) return -1;
    if (shadow.prefill && bits==8) return 0;
    return s.kt;
}
extern "C" int rk_npu_v8_12_shadow_begin(int bits,int k,int n,int domain,int fused,
                                        const int32_t* partial,size_t count) {
    if(sequence::n4::token){sequence::n4::row_t0=call_profile::now();sequence::n4::first_run=true;}
    try {
        const int tile=rk_npu_v8_12_shadow_tile(bits,k,n,domain,fused);
        if(shadow.prefill && tile==0 && !partial && !count)return 1000+shadow.next++;
        if (tile<=0 || (!partial && (shadow.fixture || count)) ||
            (partial && count!=size_t(n)*(shadow.action==4?4:(shadow.action==2?2:shadow_strategy().rows))*((k+tile-1)/tile)*(bits==4?2:1))) return -1;
        if (partial) shadow.partial.assign(partial,partial+count);
        shadow.check.fixture=shadow.fixture;
        static auto head_2048 = [] { auto s=frozen_order[152];s.nt=2048;return s; }();
        const auto& strategy=(!shadow.prefill && shadow.next==152 && sequence::s04_head)?head_2048:shadow_strategy();
        shadow.active=strategy;
        if (shadow.action==2 || shadow.action==4) {
        shadow.active.rows=shadow.action==4?4:2; shadow.active.ordinal+=shadow.action==4?3000:2000;
        static const bool coalesce = [] {const char* v=std::getenv("N4J_M2"); return v && !std::strcmp(v,"B");}();
        if (coalesce && bits==4 && shadow.active.mt==1) shadow.active.mt=2;
    }
        namespace n4=sequence::n4;
        if(n4::m2 && shadow.action==2 && !partial && !shadow.fixture){
            n4::m2_row=true; n4::acc={}; n4::first_run=true;
            n4::row_t0=call_profile::now();
        }
        sequence::begin_row(shadow.active,partial?&shadow.check:nullptr);
        shadow.linear=true;
        return shadow.prefill?strategy.ordinal:0;
    } catch (...) { return -1; }
}
extern "C" int rk_npu_v8_12_shadow_end() {
    if (!shadow.linear) return -1;
    try {
        const auto& s=shadow_strategy();
        const bool checked=sequence::row_check!=nullptr;
        const bool n4p=sequence::n4::active();
        const auto segments=sequence::end_row();
        shadow.linear=false;
        if(n4p){
            namespace n4=sequence::n4;
            const auto t=call_profile::now();
            if(!n4::first_run) n4::acc.post+=t-n4::last_exit;
            n4::acc.row_wall+=t-n4::row_t0; ++n4::acc.rows;
        }
        if(sequence::n4::m2_row){
            namespace n4=sequence::n4;
            n4::m2_row=false;
            if (s.ordinal != 2000 + int(n4::m2_index % 153)) return -1;
            auto& dst=n4::m2_rows.at(n4::m2_index++);
            dst.strategy=s;
            dst.gap_calls+=n4::acc.runs>0?n4::acc.runs-1:0;
#define N4M_ADD(f) dst.a.f+=n4::acc.f
            N4M_ADD(pre); N4M_ADD(gap); N4M_ADD(post); N4M_ADD(recheck);
            N4M_ADD(copy_in); N4M_ADD(copy_out); N4M_ADD(bo); N4M_ADD(submit);
            N4M_ADD(fence_ioctl); N4M_ADD(poll); N4M_ADD(run_wall); N4M_ADD(row_wall);
            N4M_ADD(rows); N4M_ADD(runs); N4M_ADD(jobs); N4M_ADD(polls);
            N4M_ADD(submits); N4M_ADD(bo_ops); N4M_ADD(fence_ops);
#undef N4M_ADD
        }
        if (segments!=unsigned(s.calls*__builtin_popcount(unsigned(s.mask)))) return -1;
        const auto* n4g=std::getenv("N4G_ROCKET");
        const bool mtp=n4g && std::strcmp(n4g,"1")==0;
        if(checked && (mtp || (shadow.prefill && !shadow.fixture))){
            if(sequence::compared!=shadow.partial.size())return -1;
            std::fprintf(stderr,"%s %d %zu\n",shadow.fixture?"N4G_FIXTURE_PARTIAL":"V10_PARTIAL",s.ordinal,sequence::compared);
        }
        ++shadow.next;
        return 0;
    } catch (...) { return -1; }
}
extern "C" void rk_npu_n4m_profile_enable(int enable) {
    namespace n4=sequence::n4;
    if(enable){ n4::m2_rows={}; n4::m2_index=0; n4::m2=true; return; }
    n4::m2=false;
    for (size_t i=0; i<n4::m2_index; ++i){
        const auto& r=n4::m2_rows[i];
        const auto& s=r.strategy; const auto& a=r.a;
        if(!a.rows) continue;
        std::fprintf(stderr,"N4N_NATIVE %zu %d %d %d %d %d %d %d %d %d %d %d %d %d",
                     i/153,s.ordinal-2000,s.bits,s.k,s.n,s.kt,s.nt,s.mt,s.mask,s.domain,
                     s.fused,s.pipeline,s.threads,s.calls);
        for(const auto x : {a.rows,a.runs,r.tasks,a.jobs,a.submits,a.bo_ops,a.fence_ops,a.polls,
                            a.row_wall,a.run_wall,a.pre,a.gap,a.post,a.recheck,a.copy_in,a.copy_out,
                            a.bo,a.submit,a.fence_ioctl,a.poll})
            std::fprintf(stderr," %llu",static_cast<unsigned long long>(x));
        std::fputc('\n',stderr);
    }
}
// Caller reads only at request boundaries, outside the published timer.
extern "C" void rk_npu_n4g_phase_snapshot(uint64_t* out) {
    out[0] = sequence::plans.size();
    out[1] = sequence::sent_jobs;
    out[2] = sequence::gqa_submit_count;
}
extern "C" int rk_npu_v8_12_shadow_close() {
    if (!shadow.enabled || shadow.token || shadow.linear) return -1;
    try {
        sequence::release_rows(); shadow.enabled=false;
        if (sequence::gqa_quiet) std::fprintf(stderr,"V812_GQA_COUNTS submits=%u stages=%u cpu=7\n",
                  sequence::gqa_submit_count,sequence::gqa_stage_count);
        return 0;
    }
    catch (...) { return -1; }
}
