#include "../../../extra/views.hpp"
#include "../../../extra/final.hpp"
#include <optional>
#include <sys/ioctl.h>
#include "../../../extra/rocket_pin_core.h"
// SPDX-License-Identifier: AGPL-3.0-or-later
// Private CP59-to-Rocket boundary for the frozen G1 linear recipes.
#include "sequence.hpp"
#include "native_inflight.hpp"
#include "rk_npu_device_ops.h"
#include "rk_npu_i4_regs.h"
#include "rk_npu_i4_layout.h"
#include "rocket_linux.hpp"
#include "call_profile.hpp"
#include <cstdlib>
// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rk_npu_device_ops_contract.hpp"
#include <stdexcept>
#include <vector>
namespace n2 {
namespace r=t2::npu;
struct Slice {r::View regcmd;size_t first,count;bool chain;};
struct Plan {r::Packed p;std::vector<Slice> jobs;};
inline Plan pack(const r::Bo& bo,r::View whole,bool batch,const std::vector<std::vector<uint64_t>>& programs){
    if(programs.empty())throw std::runtime_error("empty Rocket segment");
    std::vector<r::ArrayRef<uint64_t>> spans;
    for(auto& p:programs)spans.push_back({p.data(),p.size()});
    Plan result;
    const bool chain=batch && spans.size()>1;
    const auto group=chain?spans.size():1;
    for(size_t i=0,off=0;i<spans.size();i+=group){
        if(off>whole.size||whole.offset>UINT64_MAX-off)
            throw std::runtime_error("Rocket command subview bounds");
        size_t slot_words=0;
        for(size_t j=i;j<i+group;++j){
            const size_t pairs=spans[j].size/2+spans[j].size%2;
            if(pairs>((whole.size-off)/8-slot_words)/2)
                throw std::runtime_error("Rocket command subview bounds");
            slot_words+=pairs*2;
        }
        // A standalone packet contains no alignment word. Keep it outside
        // the submitted view/count, but zero it in the backing command BO.
        const size_t packet_words=chain?slot_words:spans[i].size;
        const r::View slice{whole.base,whole.offset+off,packet_words*8};
        r::Packed packet;
        if(r::pack_job(bo,slice,chain,{spans.data()+i,group},&packet)!=r::Status::ok ||
           packet.words.size()!=packet_words || packet.tasks.size()!=group)
            throw std::runtime_error("Rocket segment packing");
        result.jobs.push_back({slice,result.p.tasks.size(),packet.tasks.size(),chain});
        result.p.words.insert(result.p.words.end(),packet.words.begin(),packet.words.end());
        result.p.words.insert(result.p.words.end(),slot_words-packet_words,0);
        result.p.tasks.insert(result.p.tasks.end(),packet.tasks.begin(),packet.tasks.end());
        off+=slot_words*8;
    }
    return result;
}
} // namespace n2

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <map>
#include <memory>
#include <sched.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace t2::npu {
extern thread_local bool s04_profile;
extern bool v10_prefill_poll;
int s04_prime(int,uint32_t);
int s04_capture(int,uint32_t,int,bool);
void n4q_arm_direct_wait();
}
namespace sequence {
namespace v = rknpu2_matmul_open::detail;
namespace r = t2::npu;
namespace cp = call_profile;
void need(bool ok,const char* msg){ if(!ok)throw std::runtime_error(msg); }
static int up(int n,int unit){return (n+unit-1)/unit*unit;}
std::vector<Group> groups(const Strategy& s) {
    const bool w4=s.bits==4, chain=w4&&s.pipeline==2;
    const int cores=__builtin_popcount(unsigned(s.mask));
    const int waves=(s.k+s.kt-1)/s.kt, n_pad=up(s.n,w4?64:32);
    const int units=w4?n_pad/64:(n_pad+s.nt-1)/s.nt;
    need(cores>=2&&cores<=3&&units>=cores,"core geometry");
    need(s.rows==1 || s.rows==2 || (s.rows==4 && s.ordinal>=3000 && s.ordinal<3153) || (s.rows==128 && w4 && s.pipeline==1 && s.mt>0 &&
                      (s.a_layout==0 || s.a_layout==1)),"prefill geometry");
    const auto layout=s.a_layout==1?v::I4InputLayout::Panel8:v::I4InputLayout::Native;
    const int physical=s.rows*(w4?2:1);
    std::vector<Group> out(chain?1:waves,Group{std::vector<std::vector<Region>>(cores)});
    size_t aoff=0,boff=0;
    for(int w=0;w<waves;++w){
        const int pk=up(std::min(s.kt,s.k-w*s.kt),32);
        int n0=0;
        size_t coff=chain?size_t(w)*n_pad*4*s.rows:0;
        for(int c=0;c<cores;++c){
            const int per=units/cores+(c<units%cores);
            const int n_end=std::min(n_pad,n0+per*(w4?64:s.nt));
            while(n0<n_end){
                const int n=std::min(s.nt,n_end-n0);
                for(int m0=0;m0<physical;){
                    const int m=w4?v::i4_m_rows(physical-m0,2*s.mt,layout):s.rows;
                    const size_t abytes=size_t(m)*pk/(w4?2:1);
                    const size_t cbytes=size_t(m)*n*(w4?2:4);
                    out[chain?0:w].segment[c].push_back({(chain?aoff:0)+size_t(m0)*pk/(w4?2:1),
                        boff+size_t(n0)*pk/(w4?2:1),coff,
                        abytes,size_t(n)*pk/(w4?2:1),cbytes,w,n0,n,m0,m});
                    coff+=cbytes;
                    m0+=m;
                }
                n0+=n;
            }
        }
        need(n0==n_pad,"column partition");
        if(chain) aoff+=size_t(physical)*pk/2;
        boff+=size_t(pk)*n_pad/(w4?2:1);
    }
    need(out.size()==size_t(s.calls),"submit multiplicity");
    return out;
}
namespace {
struct Host {
    uint32_t handle, domain;
    uint64_t addr, size;
    uint8_t* ptr;
    unsigned layout=0, k=0, n=0;
    ~Host(){ ::munmap(ptr,size); }
};
struct Context {
    int fd=-1;
    r::Domain domain{};
    std::unique_ptr<r::RocketSubmit> queue;
    uint64_t next=0;
};
struct Program {
    Region area;
    Host *a, *b, *c;
    std::array<size_t,3> slots{};
    std::vector<uint64_t> words;
    const uint8_t* original;
};
struct Segment {
    Context* ctx{};
    int prime_fd=-1;
    bool direct_wait=false;
    r::MappedBo args[4]{}; // packed A, B, C, regcmd
    std::vector<Program> programs;
    std::vector<std::array<size_t,3>> offsets;
    n2::Plan packed;
    r::View inputs[2], output, cmd;
};
struct Plan {
    std::vector<Segment> segments;
    const Host* descriptor{};
    std::vector<rknpu_task> captured;
};
constexpr uint64_t tag_mask=UINT64_C(0xffff00000000ffff);
constexpr uint64_t word(uint16_t t,uint16_t a,uint32_t value=0){return (uint64_t(t)<<48)|(uint64_t(value)<<16)|a;}
std::map<int,std::map<uint32_t,std::unique_ptr<Host>>> clients;
std::map<std::array<int,3>,Context> contexts;
uint64_t pinned_w4_plans=0, pinned_w4_fds=0;
std::map<std::array<int,2>,Plan> plans;
uint64_t total_bo=0, useful_deadline=0;
uint64_t bo_peak=0;
std::array<uint64_t,4> bo_by_role{};
// W4 disgiunto in prefill: input, submit, wait, output, recheck (ns) e contatore launch.
std::array<uint64_t,6> w4_times{};
uint32_t next_handle=1;
std::map<uint32_t,uint64_t> next_address;
const char* device=nullptr;
bool is_fixture=false;
bool s04_prime=false, s04_spin=false, s04_measure=false, s04_head=false;
bool n4q_direct_wait=false;
struct S04Sample { int ordinal; size_t group; bool first; uint64_t wall, cpu; cp::Row row; unsigned jobs, tasks, probes, blocks; uint64_t copy_ns; };
std::vector<S04Sample> s04_samples;
const Strategy* row=nullptr;
const Check* row_check=nullptr;
const std::vector<Group>* group_storage=nullptr;
std::map<int,std::vector<Group>> row_groups;
unsigned group_index=0, bound_segments=0;
// The separately selected S02 bridge still writes this compatibility counter.
[[maybe_unused]] unsigned& jobs=bound_segments;
int batch_master=1;
uint64_t sent_jobs=0,sent_tasks=0,sent_chain=0;
uint64_t direct_retired=0;
size_t compared=0;
// N4A decode probes, selected only by V10_N4_PROBE=1. Plain globals: the caller thread and the
// vendor runner worker hand off through the runner mutex, so accesses are serialized.
namespace n4 {
bool on=false, token=false, first_run=true;
struct Acc { uint64_t pre,gap,post,recheck,copy_in,copy_out,bo,submit,fence_ioctl,poll,run_wall,row_wall,
             rows,runs,jobs,polls,submits,bo_ops,fence_ops; };
Acc acc{};
bool m2=false, m2_row=false;
struct M2Row { Strategy strategy{}; Acc a{}; uint64_t tasks=0, gap_calls=0; };
std::array<M2Row,64*153> m2_rows{};
size_t m2_index=0;
uint64_t row_t0=0,last_exit=0,tok_t0=0,tok_cpu0=0,tok_thr0=0;
struct Tok { uint64_t t0,t1,cpu,thr; Acc a; };
std::vector<Tok> toks;
bool active(){ return m2_row || (on && token && row && row->rows==1); }
}

[[noreturn]] void native_stop(const char* action, int rc){
    std::fprintf(stderr,"V8-11 STOP %s rc=%d\n",action,rc);
    std::fflush(stderr);
    for(;;) ::pause(); // guard owns termination on uncertain Rocket state
}
void ok(r::Result ret,const char* action){
    if(ret.status!=r::Status::ok||ret.native_rc)native_stop(action,ret.native_rc);
}
bool n4g_port();
void cpu7(){
    if(is_fixture || n4g_port())return;
    thread_local bool pinned=false;
    if(pinned&&::sched_getcpu()==7)return;
    cpu_set_t cpus; CPU_ZERO(&cpus); CPU_SET(7,&cpus);
    if(::sched_setaffinity(0,sizeof(cpus),&cpus)||::sched_getcpu()!=7)native_stop("CPU7",-errno);
    pinned=true;
}
bool n4g_port(){
    const auto* env=std::getenv("N4G_ROCKET");
    return (env && std::strcmp(env,"1")==0) || std::getenv("N4G_FC_ONLY");
}
// A synchronous CP59 submit may execute on the model thread. Preserve its
// pool mask for subsequent W8 strategy validation and host computation.
struct ScopedCpu7 {
    cpu_set_t saved{};
    bool changed=false;
    explicit ScopedCpu7(bool active){
        if(!active)return;
        if(::sched_getaffinity(0,sizeof(saved),&saved))native_stop("N4G affinity capture",-errno);
        if(CPU_COUNT(&saved)!=1 || !CPU_ISSET(7,&saved)){
            cpu_set_t only; CPU_ZERO(&only); CPU_SET(7,&only);
            if(::sched_setaffinity(0,sizeof(only),&only))native_stop("N4G CPU7 pin",-errno);
            changed=true;
        }
        if(::sched_getcpu()!=7)native_stop("N4G CPU7 placement",-EIO);
    }
    ScopedCpu7(const ScopedCpu7&)=delete;
    ScopedCpu7& operator=(const ScopedCpu7&)=delete;
    ~ScopedCpu7(){
        if(changed){
            cpu_set_t actual;
            if(::sched_setaffinity(0,sizeof(saved),&saved) || ::sched_getaffinity(0,sizeof(actual),&actual))
                native_stop("N4G affinity restore",-errno);
            if(!CPU_EQUAL(&saved,&actual))native_stop("N4G affinity restore readback",-EIO);
        }
    }
};
r::View all(const r::MappedBo& b){return {b.bo.id,0,b.bo.capacity};}
void alloc(Segment& s,int index,size_t bytes){
    need(bytes>0&&bytes<=UINT32_MAX-4095,"native allocation size");
    auto& ctx=*s.ctx;
    auto& b=s.args[index];
    ok(r::create_mapped_rocket_bo(ctx.fd,{ctx.domain,++ctx.next,1},uint32_t(bytes),&b),"create BO");
    ok(ctx.queue->add_mapped_bo(b.bo),"register BO");
    total_bo+=b.bo.capacity;
    bo_by_role.at(index)+=b.bo.capacity;
    bo_peak=std::max(bo_peak,total_bo);
}
template<class F> void access(Segment& s,int i,r::Access mode,F f){
    auto& b=s.args[i];auto z=all(b);
    ok(s.ctx->queue->begin(z,mode),"BO CPU begin");
    try {f(static_cast<uint8_t*>(b.map.addr));}
    catch (...) {ok(s.ctx->queue->end(z,mode),"BO CPU end after failure");throw;}
    ok(s.ctx->queue->end(z,mode),"BO CPU end");
}
Host& by_handle(int fd,uint64_t handle){
    need(handle&&handle<UINT32_MAX,"invalid host handle");
    return *clients.at(fd).at(uint32_t(handle));
}
Host& address(int fd,uint32_t domain,uint64_t addr,size_t bytes){
    for (const auto& kv:clients.at(fd)) {
        auto& h=*kv.second;
        if(h.domain==domain&&addr>=h.addr&&addr-h.addr<h.size){
            need(bytes<=h.size-(addr-h.addr),"tensor buffer extent");return h;
        }
    }
    throw std::runtime_error("unrecognized CP59 address");
}
void compare_partial(const Program& p,const uint8_t* result){
    if(!row_check)return;
    const auto& ref=*row_check->partial;
    const auto& g=p.area;
    for(int i=0;i<g.n && g.n0+i<row->n;++i){
        if(row->bits==4){
            for(int r=0;r<g.m;++r){
                const size_t k=(size_t(g.wave)*row->n+g.n0+i)*row->rows*2+g.m0+r;
                const size_t j=(size_t(i/8)*g.m+r)*8+i%8;
                const int32_t want=ref.at(k);
                int16_t value;
                if(row_check->fixture){
                    need(want>=INT16_MIN && want<=INT16_MAX,"fixture W4 INT16 range");
                    value=int16_t(want);
                    std::memcpy(p.c->ptr+g.c+j*2,&value,2);
                }else{
                    std::memcpy(&value,result+j*2,2);
                    if(value!=want){
                        std::fprintf(stderr,"W4 partial ordinal=%d wave=%d col=%d row=%d actual=%d expected=%d\n",
                                     row->ordinal,g.wave,g.n0+i,g.m0+r,value,want);
                        throw std::runtime_error("W4 INT16 partial differs");
                    }
                }
                ++compared;
            }
        }else{
            for (int r=0;r<g.m;++r) {
                const size_t k=(size_t(g.wave)*row->n+g.n0+i)*row->rows+r;
                const size_t j=(size_t(i/4)*g.m+r)*4+i%4;
                int32_t value;
                if(row_check->fixture){value=ref.at(k);std::memcpy(p.c->ptr+g.c+j*4,&value,4);}
                else{std::memcpy(&value,result+j*4,4);need(value==ref.at(k),"W8 INT32 partial differs");}
                ++compared;
            }
        }
    }
}
Plan decode(int fd,const rknpu_submit& req,const Group& expect){
    const unsigned cores=expect.segment.size();
    need(req.flags==(RKNPU_JOB_PC|RKNPU_JOB_PINGPONG) && req.core_mask==unsigned(row->mask) &&
         req.timeout==unsigned(row->timeout_ms)&&req.iommu_domain_id==unsigned(row->domain),"vendor request identity");
    auto& desc=by_handle(fd,req.task_obj_addr);
    need(req.task_number>0&&req.task_number<=256&&size_t(req.task_number)*sizeof(rknpu_task)<=desc.size&&desc.domain==req.iommu_domain_id,"descriptor bound");
    Plan p; p.segments.resize(cores);p.descriptor=&desc;p.captured.resize(req.task_number);
    auto& tasks=p.captured;
    std::memcpy(tasks.data(),desc.ptr,tasks.size()*sizeof(rknpu_task));
    unsigned first=0;
    for(unsigned c=0;c<cores;++c){
        auto& dst=p.segments[c];
        const auto range=req.subcore_task[c+(cores==3?2:0)];
        if(row->rows==128&&(range.task_start!=first||range.task_number!=expect.segment[c].size()))
            std::fprintf(stderr,"V10_SEGMENT ordinal=%d core=%u got=%u/%u expected=%u/%zu\n",
                         row->ordinal,c,range.task_start,range.task_number,first,expect.segment[c].size());
        need(range.task_start==first&&range.task_number==expect.segment[c].size()&&first+range.task_number<=tasks.size(),"subcore segment");
        for(unsigned j=0;j<range.task_number;++j){
            const auto& t=tasks[first+j];
            need(t.op_idx==0&&t.enable_mask==13&&t.regcfg_amount>0&&t.regcfg_amount<=256&&t.regcmd_addr%16==0,"vendor descriptor");
            auto& cmd=address(fd,req.iommu_domain_id,t.regcmd_addr,(t.regcfg_amount+4)*8);
            Program program{};program.area=expect.segment[c][j];
            program.original=cmd.ptr+(t.regcmd_addr-cmd.addr);
            program.words.resize(t.regcfg_amount+4);
            std::memcpy(program.words.data(),program.original,program.words.size()*8);
            const bool link=j+1<range.task_number;
            const auto* tail=program.words.data()+t.regcfg_amount;
            need(tail[0]==(link?word(0x101,0x10,uint32_t(tasks[first+j+1].regcmd_addr)):word(1,0))&&
                 tail[1]==word(0x101,0x14,link?(tasks[first+j+1].regcfg_amount+1)/2+1:0)&&
                 tail[2]==word(0x41,0)&&tail[3]==word(0x81,8,13),"bound tail");
            const auto& g=program.area;
            if(row->rows==128){
                const bool panel=row->a_layout==1 && g.m>=8;
                const auto has=[&](uint64_t value){
                    return std::find(program.words.begin(),program.words.begin()+t.regcfg_amount,value)
                           !=program.words.begin()+t.regcfg_amount;
                };
                need(has(word(0x201,0x100c,panel?0x20000360:0x360)) &&
                     has(word(0x201,0x1020,panel?((8<<16)|g.m/8):((g.m<<16)|1))) &&
                     has(word(0x201,0x1038,0x01010000|g.n)) &&
                     has(word(0x1001,0x4024,16*g.m)),"bound prefill geometry");
            }
            const uint64_t tags[]={word(0x201,0x1070),word(0x201,0x1110),word(0x1001,0x4020)};
            const size_t offs[]={g.a,g.b,g.c}, sizes[]={g.abytes,g.bbytes,g.cbytes};
            Host** dest[]={&program.a,&program.b,&program.c};
            for(unsigned a=0;a<3;++a){
                unsigned count=0;
                for(unsigned i=0;i<t.regcfg_amount;++i)if((program.words[i]&tag_mask)==tags[a]){
                    ++count;program.slots[a]=i;
                    const uint32_t addr=uint32_t(program.words[i]>>16);
                    auto& b=address(fd,req.iommu_domain_id,addr,sizes[a]);
                    if(addr-b.addr!=offs[a]){
                        std::fprintf(stderr,"N4G_BIND ordinal=%d core=%u task=%u wave=%d role=%c m0=%d n0=%d actual=%llu expected=%zu bytes=%zu\n",
                                     row->ordinal,c,j,g.wave,"ABC"[a],g.m0,g.n0,
                                     static_cast<unsigned long long>(addr-b.addr),offs[a],sizes[a]);
                        throw std::runtime_error("bound tensor offset");
                    }
                    *dest[a]=&b;
                }
                need(count==1,"bound tensor relocation");
            }
            need(program.a!=program.b&&program.b!=program.c&&program.a!=program.c&&program.a!=&cmd&&program.b!=&cmd&&program.c!=&cmd,"overlap CP59 buffer roles");
            dst.programs.push_back(std::move(program));
        }
        first+=range.task_number;
    }
    need(first==tasks.size(),"complete task coverage");
    return p;
}
void recheck(const Plan& p,int fd,const rknpu_submit& req,const Group& expect){
    need(req.flags==(RKNPU_JOB_PC|RKNPU_JOB_PINGPONG)&&req.core_mask==unsigned(row->mask)&&
         req.timeout==unsigned(row->timeout_ms)&&req.iommu_domain_id==unsigned(row->domain)&&
         req.task_number==p.captured.size() && &by_handle(fd,req.task_obj_addr)==p.descriptor &&
         std::memcmp(p.descriptor->ptr,p.captured.data(),p.captured.size()*sizeof(rknpu_task))==0,
         "resident vendor request changed");
    size_t first=0;
    for(size_t i=0;i<p.segments.size();++i){
        const auto& s=p.segments[i];
        const auto range=req.subcore_task[i+(p.segments.size()==3?2:0)];
        need(range.task_start==first&&range.task_number==expect.segment[i].size(),"resident core segment changed");
        first+=range.task_number;
        for(const auto& x:s.programs)
            need(std::memcmp(x.original,x.words.data(),x.words.size()*8)==0,"resident vendor program changed");
    }
}
std::array<size_t,4> packing(Segment& s){
    std::array<size_t,4> sizes{};
    std::map<size_t,size_t> a_seen,b_seen;
    for(const auto& x:s.programs){
        const auto& g=x.area;
        auto [i,inserted]=a_seen.emplace(g.a,sizes[0]);
        if(inserted)sizes[0]+=g.abytes;
        auto [j,new_weight]=b_seen.emplace(g.b,sizes[1]);
        if(new_weight)sizes[1]+=g.bbytes;
        s.offsets.push_back({i->second,j->second,sizes[2]});
        sizes[2]+=g.cbytes;sizes[3]+=up(x.words.size(),2)*8;
    }
    return sizes;
}
void translate(Segment& s){
    s.inputs[0]=all(s.args[0]);s.inputs[1]=all(s.args[1]);s.output=all(s.args[2]);s.cmd=all(s.args[3]);
    std::vector<std::vector<uint64_t>> bodies;
    bodies.reserve(s.programs.size());
    for(size_t j=0;j<s.programs.size();++j){
        const auto& x=s.programs[j];auto w=x.words;
        for(unsigned i=0;i<3;++i){
            const auto addr=s.args[i].bo.iova+s.offsets[j][i];
            need(addr<=UINT32_MAX&&addr%16==0,"Rocket address range");
            w[x.slots[i]]=(w[x.slots[i]]&tag_mask)|(addr<<16);
        }
        w[w.size()-4]=0;w[w.size()-3]=word(0x101,0x14);
        bodies.push_back(std::move(w));
    }
    s.packed=n2::pack(s.args[3].bo,s.cmd,batch_master==1,bodies);
}
void prepare(Plan& p){
    static const bool pin=[] {
        const char* v=std::getenv("N4P_W4_PIN");
        need(!v || !std::strcmp(v,"0") || !std::strcmp(v,"1"),"invalid N4P placement selector");
        return v && v[0]=='1';
    }();
    const bool place=pin && (row->rows==2 || row->rows==4) && row->bits==4 && row->mask==7 && p.segments.size()==3;
    if(place) ++pinned_w4_plans;
    unsigned core=0;
    for(auto& s:p.segments){
        const auto lane=core++;
        auto& ctx=contexts[{row->domain,int(lane),int(place)}];
        if(!ctx.queue){
            ctx.fd=r::open_rocket_node(device,r::Abi::rocket_1_1);
            if(ctx.fd<0)native_stop("open Rocket",ctx.fd);
            if(place){
                const struct drm_rocket_pin_core req{unsigned(lane),0};
                if(::ioctl(ctx.fd,DRM_IOCTL_ROCKET_PIN_CORE,&req))
                    native_stop("N4P one-shot Rocket pin",-errno);
                ++pinned_w4_fds;
            }
            ctx.domain={uint64_t(row->domain*4+core),1};
            ctx.queue=std::make_unique<r::RocketSubmit>(ctx.fd,ctx.domain,r::Abi::rocket_1_1,r::linux_rocket_io(),nullptr);
            r::Caps caps{};ok(ctx.queue->caps(ctx.domain,&caps),"Rocket caps");
            const auto read_master=r::linux_rocket_io().chain_master;
            if(!read_master || read_master(nullptr)!=batch_master || caps.chain!=(batch_master==1))
                native_stop("Rocket N2 batch master mismatch",-ESTALE);
        }
        s.ctx=&ctx;
        s.direct_wait=place && n4q_direct_wait;
        const auto sizes=packing(s);
        for(unsigned i=0;i<sizes.size();++i)alloc(s,i,sizes[i]);
        translate(s);
        if(!s.direct_wait && s04_prime && row->bits==4 && row->k==2560 && row->n==18432) {
            s.prime_fd=r::s04_prime(ctx.fd,s.args[2].bo.native_handle);
            if(s.prime_fd<0) native_stop("S04 PRIME at bind",s.prime_fd);
        }
        access(s,1,r::Access::write,[&](uint8_t* to){
            size_t prior=SIZE_MAX;
            for(size_t j=0;j<s.programs.size();++j){
                const auto& x=s.programs[j];
                if(prior!=s.offsets[j][1])std::memcpy(to+s.offsets[j][1],x.b->ptr+x.area.b,x.area.bbytes);
                prior=s.offsets[j][1];
            }
        });
        access(s,3,r::Access::write,[&](uint8_t* to){std::memcpy(to,s.packed.p.words.data(),s.packed.p.words.size()*8);});
    }
}
namespace {
bool r05_final_enabled=false,r05_final_consumed=false;
uint64_t r05_final_count[3]{};
bool r05_views_arm = false;
std::array<bool,152> r05_checked{};
bool r05_consumed = false;
uint64_t r05_bytes = 0, r05_reductions = 0, r05_byte_checks = 0;
bool r05_direct() {
    return r05_views_arm && !is_fixture && row && row->rows==128 && row->bits==4 &&
           row->k==2560 && row->n==18432 && row->mask==7 && row->pipeline==1 &&
           row->calls==2 && row->fused && row->ordinal>=1000 && row->ordinal<1152;
}
bool r05_check() { return row_check || !r05_checked.at(row->ordinal-1000); }
struct R05Read {
    r05partial::Waves views{};
    const int16_t* host[2];
    r05partial::Reduce reduce;
    void* opaque;
    bool check;

    int enter(size_t slot) {
        if (slot==6) return reduce(opaque,views,check);
        const size_t wave=slot/3, lane=slot%3;
        auto& seg=plans.at({row->ordinal,int(wave)}).segments.at(lane);
        need(!seg.programs.empty(),"R05 empty output segment");
        const auto start=seg.programs.front().area.c;
        size_t bytes=0;
        for (size_t j=0;j<seg.programs.size();++j) {
            const auto& p=seg.programs[j];
            need(reinterpret_cast<const int16_t*>(p.c->ptr)==host[wave] &&
                 p.area.c==start+bytes && seg.offsets[j][2]==bytes &&
                 p.area.cbytes<=p.c->size-p.area.c,"R05 output span binding");
            bytes+=p.area.cbytes;
        }
        need(start%2==0 && bytes%2==0 && bytes<=seg.args[2].bo.capacity,"R05 output span size");
        int rc=-1;
        access(seg,2,r::Access::read,[&](uint8_t* src) {
            views[wave][lane]={start/2,bytes/2,reinterpret_cast<const int16_t*>(src)};
            rc=enter(slot+1);
        });
        return rc;
    }
};
}

uint64_t r05_copy_out_ns = 0;
uint64_t r05_copy_out_calls = 0;
void launch(Plan& p, uint64_t deadline, size_t group){
    std::array<cp::JobTrace,3> trace{};
    std::array<r::JobId,3> tokens{};
    cp::Row local{};cp::active=&local;
    const bool family = row->bits==4 && row->k==2560 && row->n==18432;
    const bool prefill = row->rows==128;
    const bool profile = s04_measure && (prefill ? !row_check : (family || row->ordinal == 152));
    const bool n4p = n4::active();
    const bool w4t = row->rows==128 && !row_check && !is_fixture;
    if(w4t) ++w4_times[5];
    r::s04_profile=profile||n4p;
    const auto cpu_clock=prefill?CLOCK_THREAD_CPUTIME_ID:CLOCK_PROCESS_CPUTIME_ID;
    const auto start=profile?cp::now():0, begin_cpu=profile?cp::now(cpu_clock):0;
    uint64_t copy_ns=0;
    const auto w4_i0=w4t?cp::now():0;
    for(auto& s:p.segments){
        access(s,0,r::Access::write,[&](uint8_t* to){
            const auto copy_start=profile&&prefill?cp::now():0;
            const auto n4_start=n4p?cp::now():0;
            size_t prior=SIZE_MAX;
            for(size_t j=0;j<s.programs.size();++j){const auto& x=s.programs[j];
                if(prior!=s.offsets[j][0])std::memcpy(to+s.offsets[j][0],x.a->ptr+x.area.a,x.area.abytes);
                prior=s.offsets[j][0];
            }
            if(copy_start) copy_ns+=cp::now()-copy_start;
            if(n4p) n4::acc.copy_in+=cp::now()-n4_start;
        });
    }
    if(w4t) w4_times[0]+=cp::now()-w4_i0;
    NativeInFlight retention([]{native_stop("exception with possible native writer",-EIO);});
    size_t rounds=0;
    unsigned jobs_done=0,tasks_done=0,chains_done=0,probes=0,blocks=0;
    unsigned want_jobs=0,want_tasks=0,want_chains=0;
    for(const auto& s:p.segments){
        const auto tasks=unsigned(s.programs.size());
        const auto jobs=(batch_master==1)?1:tasks;
        need(tasks && s.packed.jobs.size()==jobs && s.packed.p.tasks.size()==tasks,"Rocket segment accounting");
        want_jobs+=jobs;want_tasks+=tasks;want_chains+=batch_master==1&&tasks>1;
        rounds=std::max(rounds,s.packed.jobs.size());
    }
    // Distinct fds across segments; within an fd the output BO is shared. Retire
    // its current writer before the next single task. Do not widen low-level BO validation.
    for(size_t round=0;round<rounds;++round){
        const auto w4_s0=w4t?cp::now():0;
        for(size_t j=0;j<p.segments.size();++j){
            auto& s=p.segments[j];
            if(round>=s.packed.jobs.size())continue;
            const auto& one=s.packed.jobs[round];
            trace[j]={};cp::current=&trace[j];
            r::Job send{one.regcmd,{s.packed.p.tasks.data()+one.first,one.count},{s.inputs,2},{&s.output,1},one.chain};
            if(cp::now()>=deadline)native_stop("submit deadline",-ETIMEDOUT);
            retention.attempt();
            ok(s.ctx->queue->submit(s.ctx->domain,send,&tokens[j]),"submit job");
        }
        if(w4t) w4_times[1]+=cp::now()-w4_s0;
        const auto w4_w0=w4t?cp::now():0;
        for(size_t j=0;j<p.segments.size();++j){
            auto& s=p.segments[j];
            if(round>=s.packed.jobs.size())continue;
            const auto& one=s.packed.jobs[round];cp::current=&trace[j];
            if(s.direct_wait) r::n4q_arm_direct_wait();
            else if(int rc=r::s04_capture(s.ctx->fd,s.args[2].bo.native_handle,s.prime_fd,s04_spin && family);rc)native_stop("export writer",rc);
            ok(s.ctx->queue->wait(tokens[j],deadline),"wait writer");
            direct_retired+=s.direct_wait;
            ++jobs_done;tasks_done+=unsigned(one.count);chains_done+=one.chain;
            probes+=trace[j].spin_probes;blocks+=trace[j].blocking_calls;
        }
        if(w4t) w4_times[2]+=cp::now()-w4_w0;
        retention.retired();cp::current=nullptr;
        for(size_t j=0;j<p.segments.size();++j)if(round<p.segments[j].packed.jobs.size())
            need(trace[j].cpu_wait_start==7&&trace[j].cpu_wait_return==7,"wait not on CPU7");
    }
    need(jobs_done==want_jobs&&tasks_done==want_tasks&&chains_done==want_chains,"native Rocket retire accounting");
    sent_jobs+=jobs_done;sent_tasks+=tasks_done;sent_chain+=chains_done;
    const auto w4_o0=w4t?cp::now():0;
    if (r05last::active() && !r05_check()) {
        for(const auto& s:p.segments)for(const auto& program:s.programs)r05_final_count[0]+=program.area.cbytes;
    } else if (r05_direct() && !r05_check()) {
        for(const auto& s:p.segments) for(const auto& program:s.programs) r05_bytes+=program.area.cbytes;
    } else for(auto& s:p.segments)access(s,2,r::Access::read,[&](uint8_t* from){
        const auto r05_start = prefill && !row_check ? cp::now() : 0;
        const auto copy_start=profile&&prefill?cp::now():0;
        const auto n4_start=n4p?cp::now():0;
        for(size_t j=0;j<s.programs.size();++j){
            const auto& x=s.programs[j];const auto* data=from+s.offsets[j][2];
            compare_partial(x,data);
            std::memcpy(x.c->ptr+x.area.c,data,x.area.cbytes);
        }
        if(copy_start) copy_ns+=cp::now()-copy_start;
        if (r05_start) {
            r05_copy_out_ns += cp::now() - r05_start;
            ++r05_copy_out_calls;
        }
        if(n4p) n4::acc.copy_out+=cp::now()-n4_start;
    });
    if(w4t) w4_times[3]+=cp::now()-w4_o0;
    if (n4p) {
        auto& a=n4::acc;
        a.bo+=local.bo_ioctl_ns; a.submit+=local.submit_ioctl_ns; a.fence_ioctl+=local.fence_ioctl_ns;
        a.poll+=local.poll_ns; a.jobs+=jobs_done; a.polls+=local.polls; a.submits+=local.submits;
        if(n4::m2_row) n4::m2_rows.at(n4::m2_index).tasks+=tasks_done;
        a.bo_ops+=local.prep+local.fini; a.fence_ops+=local.prime+local.export_fence+local.fence_info+local.unknown;
    }
    if (profile) {
        const auto cpu=cp::now(cpu_clock)-begin_cpu, wall=cp::now()-start;
        s04_samples.push_back({row->ordinal,group,row_check!=nullptr,wall,cpu,local,jobs_done,tasks_done,probes,blocks,copy_ns});
    }
    r::s04_profile=false;
    cp::active=nullptr;
}
int err(){errno=EINVAL;return -1;}
int host_open(const char* name){
    if(!name||std::strcmp(name,"g1-sequence-cp59"))return err();
    const int fd=0x5b00+clients.size();
    return clients.try_emplace(fd).second?fd:err();
}
void n4i_host_close(int);
void n4i_host_drop(int,uint32_t);
void host_close(int fd){n4i_host_close(fd);if(clients.count(fd)!=1||!clients.at(fd).empty())std::abort();clients.erase(fd);}
int caps(int fd,v::DeviceCaps* p){if(!clients.count(fd)||!p)return err();*p={907,true};return 0;}
int create(int fd,rknpu_mem_create* b){
    if(!clients.count(fd)||!b||b->handle||!b->size||b->size>(1u<<30)||
       (b->iommu_domain_id!=11 && (b->iommu_domain_id<13 || b->iommu_domain_id>15)))return err();
    const auto bytes=(b->size+4095)&~uint64_t(4095);
    auto& addr=next_address[uint32_t(b->iommu_domain_id)];if(!addr)addr=0x100000;
    if(addr+bytes>UINT32_MAX)return err();
    auto* mapped=static_cast<uint8_t*>(::mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    if(mapped==MAP_FAILED)return -1;
    auto x=std::unique_ptr<Host>(new Host{next_handle++,uint32_t(b->iommu_domain_id),addr,bytes,mapped});
    b->handle=x->handle;b->obj_addr=x->handle;b->dma_addr=addr;b->size=bytes;
    addr+=bytes+4096;clients[fd].emplace(x->handle,std::move(x));return 0;
}
int map(int fd,rknpu_mem_map* p){if(!p||!clients.count(fd)||!clients.at(fd).count(p->handle))return err();p->offset=p->handle;return 0;}
void* shared(int fd,size_t bytes,off_t handle){
    try {auto& b=by_handle(fd,handle);if(b.size==bytes)return b.ptr;}catch(...){ }
    errno=EINVAL;return MAP_FAILED;
}
int unmap(void*,size_t){return 0;}
int drop(int fd,rknpu_mem_destroy* p){
    if (!p || p->handle!=p->obj_addr || !clients.count(fd) || !clients.at(fd).count(p->handle)) return err();
    n4i_host_drop(fd,p->handle);
    clients.at(fd).erase(p->handle);
    return 0;
}
int sync(int fd,rknpu_mem_sync* s){
    if(!s||(s->flags!=RK_NPU_SYNC_TO_DEVICE&&s->flags!=RK_NPU_SYNC_FROM_DEVICE))return err();
    try {const auto& h=by_handle(fd,s->obj_addr);return s->offset<h.size&&s->size<=h.size-s->offset?0:err();}catch(...){return err();}
}
#include "gqa_submit.inc"
int run(int fd,rknpu_submit& req,v::SubmitFailure){
    try {
        cpu7();const auto t=cp::now();
        ScopedCpu7 affinity(n4g_port() && !is_fixture);
        if (!row && n4g_fc_scope) return submit_gqa(fd, req, t, true);
        if (!row && gqa_scope) return submit_gqa(fd, req, t);
        const bool n4p=n4::active();
        if(n4p){
            if(n4::first_run) n4::acc.pre+=t-n4::row_t0; else n4::acc.gap+=t-n4::last_exit;
            n4::first_run=false; ++n4::acc.runs;
        }
        struct N4Exit { bool on; uint64_t t; ~N4Exit(){ if(on){ n4::last_exit=cp::now(); n4::acc.run_wall+=n4::last_exit-t; } } } n4_exit{n4p,t};
        need(t<useful_deadline&&row&&group_storage&&group_index<group_storage->size(),"row submit admission");
        const auto ix=group_index++;
        const auto& expect=group_storage->at(ix);
        const auto key=std::array<int,2>{row->ordinal,int(ix)};
        auto iter=plans.find(key);
        if(iter==plans.end()){
            need(row_check,"first bind outside exactness gate");
            auto plan=decode(fd,req,expect);
            if(is_fixture){
                for(auto& s:plan.segments){
                    const auto sizes=packing(s);
                    for(unsigned i=0;i<sizes.size();++i){
                        const auto capacity=(sizes[i]+4095)&~size_t(4095);
                        s.args[i].bo={{{1,1},i+1,1},capacity,0x1000000ull+i*0x20000000ull,i+1};
                    }
                    translate(s);
                }
            }else prepare(plan);
            iter=plans.emplace(key,std::move(plan)).first;
        }else if(n4p){
            const auto r0=cp::now();
            recheck(iter->second,fd,req,expect);
            n4::acc.recheck+=cp::now()-r0;
        }else{
            const auto w4_r0=(row->rows==128&&!row_check&&!is_fixture)?cp::now():0;
            recheck(iter->second,fd,req,expect);
            if(w4_r0) w4_times[4]+=cp::now()-w4_r0;
        }
        if(is_fixture){
            for(const auto& s:iter->second.segments)for(const auto& p:s.programs)compare_partial(p,nullptr);
        }else{
            launch(iter->second,std::min(useful_deadline,cp::now()+uint64_t(req.timeout)*1000000),ix);
        }
        bound_segments+=expect.segment.size();return RK_NPU_OK;
    }catch(const std::exception& e){std::fprintf(stderr,"row %d: %s\n",row?row->ordinal:-1,e.what());return RK_NPU_ERR_SUBMIT;}
}
}
void set_gqa_scope(bool enabled) { need(!row && enabled != gqa_scope, "GQA scope"); gqa_scope = enabled; }
void configure(const char* dev,uint64_t deadline,bool fixture){
    n4i_select();
    const char* views=std::getenv("R05_PARTIAL_VIEWS");
    need(!views || !std::strcmp(views,"0") || !std::strcmp(views,"1"),"R05 selector");
    const char* last=std::getenv("R05_FINAL_VIEWS");
    need(!last || !std::strcmp(last,"0") || !std::strcmp(last,"1"),"R05 final selector");
    r05_final_enabled=last && last[0]=='1';
    r05_views_arm=views && views[0]=='1';
    device=dev;useful_deadline=deadline;is_fixture=fixture;
    batch_master=1;sent_jobs=sent_tasks=sent_chain=direct_retired=0;
    if(fixture)return;
    if(const char* master=std::getenv("V10_N2_MASTER")){
        need(!std::strcmp(master,"0")||!std::strcmp(master,"1"),"invalid N2 master selector");
        const char* selected=std::getenv("RK_NPU_S02_BACKEND");
        need(selected && !std::strcmp(selected,"adapter"),"N2 requires the frozen P6 adapter");
        batch_master=master[0]-'0';
    }
    const auto flag=[](const char* k){const char* v=std::getenv(k);return v && std::strcmp(v,"1")==0;};
    s04_prime=flag("RK_NPU_S04_PRIME");s04_spin=flag("RK_NPU_S04_SPIN");
    s04_measure=flag("RK_NPU_S04_PROFILE");s04_head=flag("RK_NPU_S04_HEAD");
    const char* direct=std::getenv("N4Q_DIRECT_WAIT");
    need(!direct || !std::strcmp(direct,"0") || !std::strcmp(direct,"1"),"invalid N4Q direct wait selector");
    n4q_direct_wait=flag("N4Q_DIRECT_WAIT");
    need(!n4q_direct_wait || (!s04_spin && !s04_measure),"N4Q direct wait requires S04 probes off");
    std::fprintf(stderr,"N4Q_DIRECT_WAIT=%d\n",int(n4q_direct_wait));
    r::v10_prefill_poll=flag("V10_PREFILL_ROCKET");
    if(s04_measure)s04_samples.reserve(9000);
    std::fprintf(stderr,"S04_SELECT prime=%d spin=%d head=%d profile=%d\n",s04_prime,s04_spin,s04_head,s04_measure);
    if(const char* probe=std::getenv("V10_N4_PROBE")){
        need(!std::strcmp(probe,"0")||!std::strcmp(probe,"1"),"invalid N4 probe selector");
        n4::on=probe[0]=='1';
        std::fprintf(stderr,"V10_N4_SELECT probe=%d\n",int(n4::on));
        if(n4::on)n4::toks.reserve(512);
    }
}
void begin_row(const Strategy& s,const Check* ck){
    need(!row,"overlapping row");row=&s;row_check=ck;group_index=bound_segments=0;compared=0;
    r05_final_consumed=false;
    r05_consumed=false;
    if(!n4g_port())cpu7();
    if(!row_groups.count(s.ordinal))row_groups.emplace(s.ordinal,groups(s));
    group_storage=&row_groups.at(s.ordinal);
}
unsigned end_row(){
    need(row&&group_storage&&group_index==group_storage->size(),"missing vendor submit");
    need(!r05last::active() || r05_final_consumed,"R05 missing final consumer");
    need(!r05_direct() || r05_consumed,"R05 consumer missing");
    row=nullptr;row_check=nullptr;return bound_segments;
}
uint64_t bo_bytes(){return total_bo;}
void release_rows(){
    if(!is_fixture) std::fprintf(stderr,"N4Q_WAIT_RETIRED %llu\n",(unsigned long long)direct_retired);
    need(!row && !n4g_fc_scope,"release during row");
    n4i_devices.clear();
    if(is_fixture){plans.clear();return;}
    std::fprintf(stderr,"N4O_FRAME mode=%d stages=%llu created=%llu reused=%llu cmd_uploads=%llu freed=%llu live_bytes=%llu peak_bytes=%llu\n",
                 int(n4o_frames), (unsigned long long)n4o_stat[0], (unsigned long long)n4o_stat[1],
                 (unsigned long long)n4o_stat[2], (unsigned long long)n4o_stat[3], (unsigned long long)n4o_stat[4],
                 (unsigned long long)n4o_stat[5], (unsigned long long)n4o_stat[6]);
    if(pinned_w4_plans) std::fprintf(stderr,"N4P_W4_PIN plans=%llu fds=%llu\n",
                 (unsigned long long)pinned_w4_plans,(unsigned long long)pinned_w4_fds);
    std::fprintf(stderr,"V10_N2_NATIVE master=%d jobs=%llu tasks=%llu batched_jobs=%llu\n",batch_master,
                 (unsigned long long)sent_jobs,(unsigned long long)sent_tasks,(unsigned long long)sent_chain);
    if(r::v10_prefill_poll)
        std::fprintf(stderr,"V10_BO %llu %llu %llu %llu\n",(unsigned long long)bo_by_role[0],
                     (unsigned long long)bo_by_role[1],(unsigned long long)bo_by_role[2],(unsigned long long)bo_by_role[3]);
    if(n4::on){
        // idx t0 t1 process_cpu thread_cpu pre gap post recheck copy_in copy_out bo submit fence_ioctl poll
        // run_wall row_wall rows runs jobs polls submits bo_ops fence_ops
        std::fprintf(stderr,"V10_N4_TOKENS %zu\n",n4::toks.size());
        for(size_t i=0;i<n4::toks.size();++i){
            const auto& k=n4::toks[i];const auto& a=k.a;
            std::fprintf(stderr,"V10_N4_TOKEN %zu",i);
            for(uint64_t v:{k.t0,k.t1,k.cpu,k.thr,a.pre,a.gap,a.post,a.recheck,a.copy_in,a.copy_out,a.bo,a.submit,
                            a.fence_ioctl,a.poll,a.run_wall,a.row_wall,a.rows,a.runs,a.jobs,a.polls,a.submits,a.bo_ops,a.fence_ops})
                std::fprintf(stderr," %llu",(unsigned long long)v);
            std::fputc('\n',stderr);
        }
    }
    for(const auto& p:s04_samples){
        const auto& r=p.row;
        std::fprintf(stderr,"S04_CALL %d %zu %d %llu %llu %u %u %u %u",p.ordinal,p.group,p.first,
                     (unsigned long long)p.wall,(unsigned long long)p.cpu,p.jobs,p.tasks,p.probes,p.blocks);
        for(auto v:{r.prep,r.fini,r.submits,r.prime,r.export_fence,r.fence_info,r.polls,r.unknown,r.fence_info_ok,
                    r.bo_ioctl_ns,r.submit_ioctl_ns,r.fence_ioctl_ns,r.poll_ns,r.master_ns})std::fprintf(stderr," %llu",(unsigned long long)v);
        if(p.ordinal>=1000)std::fprintf(stderr," %llu",(unsigned long long)p.copy_ns);
        std::fputc('\n',stderr);
    }
    for(auto& kv:plans)for(auto& s:kv.second.segments){
      if(s.prime_fd>=0 && ::close(s.prime_fd))native_stop("S04 close persistent PRIME",-errno);
      for(auto& b:s.args){
        ok(s.ctx->queue->reject_release(b.bo.id),"unregister BO");
        ok(r::destroy_idle_mapped_rocket_bo(s.ctx->fd,b),"free BO");
      }
    }
    plans.clear();
    for(auto& kv:contexts){auto& ctx=kv.second;ctx.queue.reset();if(::close(ctx.fd))native_stop("close Rocket",-errno);}
    contexts.clear();
}
}

namespace rknpu2_matmul_open::detail {
const rk_npu_device_ops& vendor_device_ops(){
    using namespace sequence;
    static const rk_npu_device_ops callbacks{host_open,host_close,caps,create,map,shared,unmap,drop,
        [](int,drm_gem_close*){return err();},[](int,drm_prime_handle*){return err();},
        [](int,drm_prime_handle*){return err();},sync,run};
    return callbacks;
}
}

#include "g1_shadow.inc"

extern "C" int rk_npu_n4i_seal_packed_fp16(int fd,const rk_npu_mem* mem,unsigned k,unsigned n,unsigned layout) {
    return sequence::n4i_seal(fd,*mem,k,n,layout);
}
namespace r05last {
bool active(){
    using namespace sequence;
    return r05_final_enabled && !is_fixture && row && row->rows==128 && row->bits==4 &&
           !row->fused && row->pipeline==1 && row->mask==7 && row->calls>=2 &&
           row->ordinal>=1000 && row->ordinal<1152;
}
struct Reading {
    sequence::Plan& plan;
    const int16_t* host;
    Reduce reduce;
    void* opaque;
    bool check;
    Spans spans;
    int lane(size_t i){
        using namespace sequence;
        if(i==plan.segments.size())return reduce(opaque,spans,check);
        auto& seg=plan.segments[i];
        int rc=-1;
        access(seg,2,r::Access::read,[&](uint8_t* src){
            for(size_t p=0;p<seg.programs.size();p++){
                const auto& job=seg.programs[p];
                const size_t host_off=job.area.c, bo_off=seg.offsets[p][2], bytes=job.area.cbytes;
                need(reinterpret_cast<const int16_t*>(job.c->ptr)==host && bytes &&
                     !((host_off|bo_off|bytes)&1) && host_off<=job.c->size && bytes<=job.c->size-host_off &&
                     bo_off<=seg.args[2].bo.capacity && bytes<=seg.args[2].bo.capacity-bo_off,"R05 final range");
                spans.push_back({host_off/2,bytes/2,reinterpret_cast<const int16_t*>(src+bo_off)});
            }
            rc=lane(i+1);
        });
        return rc;
    }
};
bool check_all(){return sequence::r05_check();}
struct MultiRead {
    const std::vector<const int16_t*>& hosts;
    std::vector<const Spans*> spans;
    MultiReduce reduce;
    void* opaque;
    bool check;
    int wave(size_t i){
        if(i==hosts.size())return reduce(opaque,spans,check);
        auto& plan=sequence::plans.at({sequence::row->ordinal,int(i)});
        sequence::need(plan.segments.size()==3,"multi-wave lanes");
        struct Next {MultiRead* self;size_t index;} next{this,i};
        Reading reader{plan,hosts[i],[](void* arg,const Spans& s,bool){
            auto& x=*static_cast<Next*>(arg);
            x.self->spans[x.index]=&s;
            return x.self->wave(x.index+1);
        },&next,check,{}};
        return reader.lane(0);
    }
};
int read_all(const std::vector<const int16_t*>& hosts,MultiReduce fn,void* arg){
    using namespace sequence;
    need(active() && !r05_final_consumed && hosts.size()>2 && hosts.size()==size_t(row->calls) &&
         group_index==hosts.size(),"multi-wave writer drain");
    MultiRead reader{hosts,std::vector<const Spans*>(hosts.size()),fn,arg,r05_check()};
    const int rc=reader.wave(0);
    if(!rc){
        r05_checked.at(row->ordinal-1000)=true;
        r05_final_consumed=true;
        ++r05_final_count[1];
        r05_final_count[2]+=reader.check;
    }
    return rc;
}
int read_first(const int16_t* host,Reduce reduce,void* opaque){
    using namespace sequence;
    need(active() && row->calls==2 && group_index==2 && !r05_final_consumed,"two-wave workers not drained");
    auto& p=plans.at({row->ordinal,0});
    need(p.segments.size()==3,"first wave lane count");
    Reading reader{p,host,reduce,opaque,r05_check(),{}};
    return reader.lane(0);
}
int read(const int16_t* host,Reduce reduce,void* opaque){
    using namespace sequence;
    need(active() && !r05_final_consumed && group_index==size_t(row->calls),"R05 final worker drain");
    auto& p=plans.at({row->ordinal,row->calls-1});
    need(p.segments.size()==3,"R05 G1 final lanes");
    Reading reader{p,host,reduce,opaque,r05_check(),{}};
    int rc=reader.lane(0);
    if(!rc){
        r05_checked.at(row->ordinal-1000)=true;
        r05_final_consumed=true;
        ++r05_final_count[1];
        r05_final_count[2]+=reader.check;
    }
    return rc;
}
}
extern "C" void r05_final_stats(uint64_t* out){
    std::copy_n(sequence::r05_final_count,3,out);
}

namespace r05partial {
bool active() { return sequence::r05_direct(); }
int read_two(const int16_t* a,const int16_t* b,Reduce consume,void* opaque) {
    using namespace sequence;
    need(r05_direct() && !r05_consumed && a!=b && group_index==2,"R05 two wave lifetime");
    const bool check=r05_check();
    R05Read reader{{},{a,b},consume,opaque,check};
    const int rc=reader.enter(0);
    if(!rc) {
        r05_checked.at(row->ordinal-1000)=true;
        r05_consumed=true;
        ++r05_reductions;
        r05_byte_checks+=check;
    }
    return rc;
}
}
extern "C" void rk_npu_r05_views(uint64_t* out) {
    out[0]=sequence::r05_bytes;
    out[1]=sequence::r05_reductions;
    out[2]=sequence::r05_byte_checks;
}
extern "C" void rk_npu_r05_copy(uint64_t* out) {
    out[0] = sequence::r05_copy_out_ns;
    out[1] = sequence::r05_copy_out_calls;
}
extern "C" void rk_npu_w4_times(uint64_t* out) {
    out[0] = sequence::w4_times[0];
    out[1] = sequence::w4_times[1];
    out[2] = sequence::w4_times[2];
    out[3] = sequence::w4_times[3];
    out[4] = sequence::w4_times[4];
    out[5] = sequence::w4_times[5];
}
extern "C" void rk_npu_n4i_snapshot(uint64_t* out) {
    std::copy(sequence::n4i_stat.begin(),sequence::n4i_stat.end(),out);
}

extern "C" int rk_npu_n4g_fc_scope(int entering) {
    using namespace sequence;
    if (!shadow.enabled || row || gqa_scope || bool(entering)==n4g_fc_scope) return -1;
    if (entering) { n4g_fc_stages=0; n4g_k=n4g_n=2560; }
    n4g_fc_scope=bool(entering);
    return entering ? 0 : int(n4g_fc_stages);
}

extern "C" uint64_t rk_npu_v9_bo_peak() { return sequence::bo_peak; }

extern "C" int rk_npu_n4g_draft_scope(int m, int k, int n) {
    using namespace sequence;
    if (!m) return rk_npu_n4g_fc_scope(0);
    if (m!=1 && m!=2 && m!=3 && m!=127 && m!=128) return -1;
    const bool shape = (k==2560 && (n==1024 || n==2560 || n==4096)) ||
        ((k==4096 || k==3072) && n==2560);
    if (!shape || rk_npu_n4g_fc_scope(1)) return -1;
    n4g_k=k; n4g_n=n;
    return 0;
}
