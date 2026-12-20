// SPDX-License-Identifier: AGPL-3.0-or-later
#include <cstdlib>
#include <string_view>
#include <sys/stat.h>
#include "s02_linear.hpp"
namespace s02 {
int initialize_runtime() noexcept;
static thread_local bool active = false;
bool selected() { return active && sequence::row; }
// Keep the adapter's qualification pass, prefill and non-chain rows.
static thread_local bool decode_chains = false;
static thread_local uint64_t chain_calls = 0, planned_calls = 0;
bool selected_chain() {
    using namespace sequence;
    return selected() || (decode_chains && row && !row_check && row->rows==1 &&
                          row->bits==4 && row->pipeline==2 && row->calls==1);
}
bool selected_bridge() { return active; }
bool fixture_w4_ready() {
    using namespace sequence;
    return is_fixture && row && row->bits==4 && row->pipeline==2 && row->calls==1 &&
           group_index==0 && row_check && row_check->fixture;
}
int fixture_w4_partial(int wave,int col,int native_n,int16_t* out) {
    using namespace sequence;
    if (!fixture_w4_ready()) return RK_NPU_ERR_SUBMIT;
    for (int i=0;i<native_n && col+i<row->n;++i) {
        const auto k=(size_t(wave)*row->n+col+i)*2;
        const size_t j=size_t(i/8)*16+i%8;
        out[j]=int16_t(row_check->partial->at(k));
        out[j+8]=int16_t(row_check->partial->at(k+1));
    }
    return RK_NPU_OK;
}
int commit_w4(bool fixture) {
    using namespace sequence;
    if (!row || group_index || is_fixture!=fixture || !group_storage || group_storage->size()!=1)
        return RK_NPU_ERR_SUBMIT;
    ++group_index;
    const auto segments=group_storage->front().segment.size();
    jobs+=segments;
    if(fixture) std::fprintf(stderr,"S02_T1_FIXTURE kind=linear ordinal=%d segments=%zu native_ioctl=0 source=injected-w4-partials\n",
                 row->ordinal,segments);
    return RK_NPU_OK;
}
int fixture_commit_w4() { return commit_w4(true); }
int native_commit_w4(bool planned) {
    const int rc=commit_w4(false);
    if (!rc && decode_chains) {
        // Each populated slot retires one job, including multi-task chains.
        sequence::sent_jobs+=sequence::group_storage->front().segment.size();
        ++chain_calls;
        planned_calls+=planned;
    }
    return rc;
}
int nonchain_w4_key(NativeKey& key,unsigned wave,int waves,uint64_t& deadline,bool& fixture) {
    using namespace sequence;
    if (!row || row->bits!=4 || row->pipeline==2 || row->calls!=waves ||
        !group_storage || wave!=group_index || wave>=group_storage->size() ||
        key.domain!=unsigned(row->domain) || key.mask!=unsigned(row->mask) ||
        (is_fixture && (!row_check || !row_check->fixture))) return RK_NPU_ERR_SUBMIT;
    key.ordinal=unsigned(row->ordinal);
    key.group=wave;
    fixture=is_fixture;
    deadline=std::min(useful_deadline,cp::now()+uint64_t(row->timeout_ms)*1000000);
    return deadline>cp::now() ? RK_NPU_OK : RK_NPU_ERR_SUBMIT;
}
int nonchain_w4_partial(unsigned slot,size_t task,int wave,int col,int n,const int16_t* actual,int16_t* inject) {
    using namespace sequence;
    const auto& g=group_storage->at(wave).segment.at(slot).at(task);
    if(g.wave!=wave || g.n0!=col || g.n!=n || bool(inject)==bool(actual) || (inject && !is_fixture)) return RK_NPU_ERR_SUBMIT;
    if(!row_check) return RK_NPU_OK;
    for (int i=0;i<n && col+i<row->n;++i) {
        const size_t k=(size_t(wave)*row->n+col+i)*2;
        const size_t j=size_t(i/8)*16+i%8;
        const auto hi=row_check->partial->at(k), lo=row_check->partial->at(k+1);
        if(inject) { inject[j]=int16_t(hi); inject[j+8]=int16_t(lo); }
        else if(actual[j]!=hi || actual[j+8]!=lo) return RK_NPU_ERR_SUBMIT;
    }
    return RK_NPU_OK;
}
int nonchain_w4_commit(unsigned wave) {
    using namespace sequence;
    if(!row || wave!=group_index || !group_storage || wave>=group_storage->size()) return RK_NPU_ERR_SUBMIT;
    const size_t segments=group_storage->at(wave).segment.size();
    ++group_index;
    jobs+=segments;
    if(is_fixture) std::fprintf(stderr,"S02_T1_FIXTURE kind=linear ordinal=%d pipeline=nonchain group=%u segments=%zu native_ioctl=0 source=injected-w4-partials\n",
                               row->ordinal,wave,segments);
    return RK_NPU_OK;
}
int native_w4_key(NativeKey& key,uint64_t& deadline) {
    using namespace sequence;
    if (is_fixture || !row || group_index || row->bits!=4 || row->pipeline!=2 || row->calls!=1 ||
        key.domain!=unsigned(row->domain) || key.mask!=unsigned(row->mask)) return RK_NPU_ERR_SUBMIT;
    key.ordinal=unsigned(row->ordinal);
    deadline=std::min(useful_deadline,cp::now()+uint64_t(row->timeout_ms)*1000000);
    return deadline>cp::now() ? RK_NPU_OK : RK_NPU_ERR_SUBMIT;
}
int w8_group_key(NativeKey& key,int waves,uint64_t& deadline,bool& fixture) {
    using namespace sequence;
    if(!row || row->bits!=8 || row->calls!=waves || !group_storage ||
       key.group!=group_index || key.group>=group_storage->size() ||
       key.domain!=unsigned(row->domain) || key.mask!=unsigned(row->mask) ||
       (is_fixture && (!row_check || !row_check->fixture))) return RK_NPU_ERR_SUBMIT;
    key.ordinal=unsigned(row->ordinal);
    fixture=is_fixture;
    if(!key.group) deadline=std::min(useful_deadline,cp::now()+uint64_t(row->timeout_ms)*1000000);
    return deadline>cp::now() ? RK_NPU_OK : RK_NPU_ERR_SUBMIT;
}
int w8_partial(unsigned slot,size_t task,int wave,int col,int n,const int32_t* actual,int32_t* inject) {
    using namespace sequence;
    const auto& g=group_storage->at(wave).segment.at(slot).at(task);
    if(g.wave!=wave || g.n0!=col || g.n!=n || is_fixture!=bool(inject)) return RK_NPU_ERR_SUBMIT;
    if(!row_check) return RK_NPU_OK;
    for(int i=0;i<n && col+i<row->n;++i) {
        const auto ref=row_check->partial->at(size_t(wave)*row->n+col+i);
        if(inject) inject[i]=ref;
        else if(actual[i]!=ref) return RK_NPU_ERR_SUBMIT;
    }
    return RK_NPU_OK;
}
int w8_commit(unsigned group) {
    using namespace sequence;
    if(!row || group!=group_index || !group_storage || group>=group_storage->size()) return RK_NPU_ERR_SUBMIT;
    const size_t segments=group_storage->at(group).segment.size();
    ++group_index;
    jobs+=segments;
    if(is_fixture) std::fprintf(stderr,"S02_T1_FIXTURE kind=linear ordinal=%d bits=8 group=%u segments=%zu native_ioctl=0 source=injected-w8-partials\n",
                               row->ordinal,group,segments);
    return RK_NPU_OK;
}
}
#include "s02_attention_select.hpp"
uint64_t s02::attention_deadline(bool fixture,unsigned timeout_ms){
    if(!active || !shadow.enabled || !shadow.token || shadow.linear || shadow.fixture!=fixture)return 0;
    const auto now=call_profile::now();
    if(now>=sequence::useful_deadline)return 0;
    return now+std::min(sequence::useful_deadline-now,uint64_t(timeout_ms)*1000000u);
}
extern "C" [[gnu::noinline]] int rk_npu_s02_backend_mode() { return s02::active ? 1 : 0; }
extern "C" int rk_npu_v8_12_shadow_open(const char* device,uint64_t deadline,int quiet) {
    try {
        if (shadow.enabled) return -1;
        const auto choice=s02::read_selection(), first=s02::cache_selection();
        if(choice.t1!=first.t1 || choice.fixture!=first.fixture)return -1;
        const char* opt=std::getenv("RK_NPU_S02_DECODE_CHAINS");
        if(opt && (std::strcmp(opt,"1") || choice.t1 || choice.fixture)) return -1;
        const bool native=choice.t1 || opt;
        if(native && (s02::initialize_runtime() ||
           (!choice.fixture && (!device || std::strcmp(device,s02::attention_node)))))return -1;
        if(choice.fixture)device=nullptr;
        if(native && device && s02::start_native(device))return -1;
        const int rc=s02_original_shadow_open(device,deadline,quiet);
        if (rc) { s02::close_native(); return rc; }
        s02::decode_chains=opt!=nullptr;
        s02::chain_calls=s02::planned_calls=0;
        s02::active=choice.t1;
        std::fprintf(stderr,"S02_SELECT mode=%s fixture=%d\n",rk_npu_s02_backend_mode()?s02::runtime_mode():"adapter",int(!device));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"S02_SELECT_ERROR %s\n",e.what());
        return -1;
    }
}
extern "C" int rk_npu_v8_12_shadow_close() {
    const int rc=s02_original_shadow_close();
    if(!rc) {
        if(s02::decode_chains)
            std::fprintf(stderr,"S02_DECODE mode=%s calls=%llu planned=%llu\n",s02::runtime_mode(),
                         (unsigned long long)s02::chain_calls,(unsigned long long)s02::planned_calls);
        s02::decode_chains=s02::active=false;
        s02::close_native();
    }
    return rc;
}
