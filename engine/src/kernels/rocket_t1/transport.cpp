// SPDX-License-Identifier: AGPL-3.0-or-later
#include "transport.hpp"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <system_error>

namespace rocket_t1 {
namespace r=t2::npu;
namespace {
constexpr uint64_t second=1000000000, page=4096;
constexpr uint64_t tag_mask=UINT64_C(0xffff00000000ffff);
constexpr uint64_t tags[]{UINT64_C(0x0201000000001070),UINT64_C(0x0201000000001110),UINT64_C(0x1001000000004020)};
constexpr const char* names[]{"prep","fini","submit","prime","export","status","ppoll","master"};
static_assert(sizeof(drm_rocket_task)==8 && sizeof(drm_rocket_job)==48 && sizeof(drm_rocket_submit)==24);
static_assert(std::size(names)==size_t(Op::count));
std::atomic<uint64_t> generation{0};

void need(bool ok,const char* why) { if(!ok) throw std::invalid_argument(why); }
void check(int rc,const char* why) { if(rc) throw std::system_error(-rc,std::generic_category(),why); }
void check(r::Result r,const char* why) {
    if(r.status!=r::Status::ok||r.native_rc)check(r.native_rc<0?r.native_rc:-EIO,why);
}
bool same(r::Id a,r::Id b) {
    return a.domain.id==b.domain.id && a.domain.generation==b.domain.generation &&
           a.allocation==b.allocation && a.generation==b.generation;
}
struct ScopedFd {
    Io& io;
    int fd=-1;
    ~ScopedFd(){if(fd>=0)io.close(fd);}
};
template<class F> int measured(Io& io, Profile* p, unsigned s, Op op, F&& f, size_t view=0,size_t cap=0) {
    if(!p)return f();
    const auto start=io.now();
    int rc=f();
    const auto end=io.now();
    auto& m=p->slot[s][size_t(op)];
    ++m.attempts;
    if(rc<0)m.last_error=-rc;
    else{++m.successes;m.view+=view;m.capacity+=cap;}
    if(end>=start && end!=UINT64_MAX)m.ns+=end-start;
    return rc;
}

class LinuxIo final:public Io {
    std::string path_;
public:
    explicit LinuxIo(std::string path):path_(std::move(path)){}
    int open(unsigned,unsigned) override {return r::open_rocket_node(path_.c_str(),r::Abi::rocket_1_1);}
    int chain_enabled() override {return r::linux_rocket_io().chain_master(nullptr);}
    r::MappedBo allocate(int fd,r::Id id,uint32_t bytes) override {
        r::MappedBo bo{};
        check(r::create_mapped_rocket_bo(fd,id,bytes,&bo),"CREATE_BO/map");
        return bo;
    }
    void release(int fd,const r::MappedBo& bo) noexcept override {
        const auto rc=r::destroy_idle_mapped_rocket_bo(fd,bo);
        if(rc.status!=r::Status::ok)std::fprintf(stderr,"rocket T1 idle BO release: %d\n",rc.native_rc);
    }
    int ioctl(int fd,unsigned long op,void* data) override {return ::ioctl(fd,op,data)<0?-errno:0;}
    int poll(int fd,uint64_t ns) override {
        pollfd p{fd,POLLIN,0};
        timespec relative{time_t(ns/second),long(ns%second)};
        const int rc=::ppoll(&p,1,&relative,nullptr);
        return rc<0?-errno:rc==0?0:p.revents;
    }
    uint64_t now() override {
        timespec t{};
        if(::clock_gettime(CLOCK_MONOTONIC,&t)<0 || t.tv_sec<0 || uint64_t(t.tv_sec)>=(UINT64_MAX/second))return UINT64_MAX;
        return uint64_t(t.tv_sec)*second+uint64_t(t.tv_nsec);
    }
    void close(int fd) noexcept override {::close(fd);}
};
}
std::unique_ptr<Io> linux_io(std::string path) {return std::make_unique<LinuxIo>(std::move(path));}
Settings Settings::from_env(){
    const char* mode=std::getenv("RK_NPU_ROCKET_MODE");
    const char* profile=std::getenv("RK_NPU_ROCKET_PROFILE");
    need(!mode || !std::strcmp(mode,"T1") || !std::strcmp(mode,"T3"),"RK_NPU_ROCKET_MODE must be T1 or T3");
    need(!profile || !std::strcmp(profile,"0") || !std::strcmp(profile,"1"),"RK_NPU_ROCKET_PROFILE must be 0 or 1");
    return {mode && !std::strcmp(mode,"T3")?Mode::t3:Mode::t1,profile && profile[0]=='1'};
}
uint64_t Profile::total_ioctls() const noexcept {
    uint64_t n=0;
    for(const auto& s:slot)for(size_t i=0;i<size_t(Op::wait);++i)n+=s[i].attempts;
    return n;
}
uint64_t Profile::cap_bytes() const noexcept {
    uint64_t n=0;
    for(const auto& s:slot)n+=s[size_t(Op::prep)].capacity+s[size_t(Op::fini)].capacity;
    return n;
}
void Profile::emit(FILE* fp) const {
    const char* stage=kind==Kind::linear?"linear":kind==Kind::qk?"QK":"PV";
    auto u=[](uint64_t x){return static_cast<unsigned long long>(x);};
    std::fprintf(fp,"rocket_call id=%llu mode=%s completion_variant=r2_full_sync_cached_prime kind=%s mask=%u rc=%d ioctl=%llu sync_capacity=%llu waits=%llu pack_us=%.3f reduce_us=%.3f translate_us=%.3f",
        u(call_id),mode==Mode::t3?"T3":"T1",stage,segments,result,u(total_ioctls()),u(cap_bytes()),u(logical_waits),pack_ns/1000.,reduce_ns/1000.,translate_ns/1000.);
    for(unsigned s=0;s<slot.size();++s)if(segments&(1u<<s))for(size_t i=0;i<slot[s].size();++i){
        const auto& m=slot[s][i];
        std::fprintf(fp," s%u_%s=%llu/%llu/%llu/%d/%.3f/%llu/%llu",s,names[i],u(m.attempts),u(m.successes),u(m.retries),m.last_error,m.ns/1000.,u(m.view),u(m.capacity));
    }
    std::fputc('\n',fp);
}
struct Domain::Worker {
    std::mutex mutex;
    std::condition_variable cv;
    bool stop=false;
    const SlotWork* work=nullptr;
    Profile* profile=nullptr;
    int result=0;
    std::thread thread;
    explicit Worker(unsigned slot):thread([this,slot]{
        std::unique_lock lock(mutex);
        for(;;) {
            cv.wait(lock,[&]{return work || stop;});
            if(stop)return;
            lock.unlock();
            try { result=(*work)(slot,profile); }
            catch (...) { result=-EIO; }
            lock.lock();
            work=nullptr;
            cv.notify_one();
        }
    }){}
    ~Worker(){
        { std::lock_guard lock(mutex); stop=true; }
        cv.notify_one();
        thread.join();
    }
    void start(const SlotWork& next,Profile* p){
        std::lock_guard lock(mutex);
        work=&next; profile=p;
        cv.notify_one();
    }
    int join(){
        std::unique_lock lock(mutex);
        cv.wait(lock,[&]{return !work;});
        return result;
    }
};
Domain::Domain(Io& io,unsigned id,Mode mode):io_(io),id_(id),thread_(std::this_thread::get_id()){
    if(mode==Mode::t3)
        for(unsigned i=0;i<workers_.size();++i)workers_[i]=std::make_unique<Worker>(i);
}
bool Domain::owner() const noexcept{return thread_==std::this_thread::get_id();}
bool Domain::owns(unsigned slot) const noexcept {
    return owner() || (workers_[slot] && workers_[slot]->thread.get_id()==std::this_thread::get_id());
}
void Domain::require_owner() const {need(owner() && !failed_,"unavailable Rocket domain");}
int Domain::dispatch(unsigned mask,Profile* p,const SlotWork& work){
    if(!owner() || !threaded() || (mask&~7u))return -EINVAL;
    // Distinct profiles during execution; merge only after each worker joins.
    std::array<Profile,3> local;
    for(unsigned i=0;i<3;++i)if(mask&(1u<<i))workers_[i]->start(work,p?&local[i]:nullptr);
    int result=0;
    for(unsigned i=0;i<3;++i)if(mask&(1u<<i)){
        const int rc=workers_[i]->join();
        if(!result)result=rc;
        if(!p)continue;
        const auto& q=local[i];
        p->logical_waits+=q.logical_waits;
        p->pack_ns+=q.pack_ns;
        p->reduce_ns+=q.reduce_ns;
        for(size_t j=0;j<q.slot[i].size();++j){
            auto& d=p->slot[i][j];const auto& s=q.slot[i][j];
            d.attempts+=s.attempts;d.successes+=s.successes;d.retries+=s.retries;
            d.ns+=s.ns;d.view+=s.view;d.capacity+=s.capacity;
            if(s.last_error)d.last_error=s.last_error;
        }
    }
    return result;
}
Domain::~Domain(){
    for(auto& w:workers_)w.reset();
    for(auto& s:slots_){
        if(s.uncertain){
            // A possibly live writer retains all device resources until process exit.
            // Never recycle a failed domain or reuse its fds in a subsequent program.
            std::fprintf(stderr,"rocket T1: retaining uncertain context fd=%d until process exit\n",s.fd);
            continue;
        }
        for(auto& b:s.bos){
            if(b->prime_>=0)io_.close(b->prime_);
            io_.release(s.fd,b->mem_);
        }
        if(s.fd>=0)io_.close(s.fd);
    }
}
Bo& Domain::create(unsigned slot,uint32_t bytes){
    require_owner();
    need(slot<slots_.size()&&bytes&&bytes<=UINT32_MAX-(page-1),"Rocket BO request");
    const uint32_t cap=(bytes+page-1)&~(page-1);
    auto& s=slots_[slot];
    if(s.fd<0){
        const int fd=io_.open(id_,slot);
        if(fd<0)check(fd,"open Rocket r2 context");
        s.fd=fd;
        s.generation=++generation;
    }
    need(s.allocation<UINT64_MAX,"BO generation exhausted");
    s.bos.reserve(s.bos.size()+1);
    auto bo=std::make_unique<Bo>();
    const r::Id id{{uint64_t(id_)*3+slot,s.generation},++s.allocation,1};
    bo->mem_=io_.allocate(s.fd,id,cap);
    uint32_t address=0;
    if(!same(id,bo->mem_.bo.id)||!same(id,bo->mem_.map.base)||bo->mem_.map.actual_bytes!=cap||
       !bo->mem_.map.addr||bo->capacity()!=cap||r::resolve_view(bo->mem_.bo,{id,0,cap},&address)!=r::Status::ok){
        io_.release(s.fd,bo->mem_);
        check(-EPROTO,"invalid mapped Rocket BO");
    }
    bo->domain_=this;
    bo->slot_=slot;
    s.bos.push_back(std::move(bo));
    return *s.bos.back();
}
int Domain::call(unsigned slot,Profile* p,Op op,int fd,unsigned long code,void* request,size_t view,size_t capacity){
    return measured(io_,p,slot,op,[&]{return io_.ioctl(fd,code,request);},view,capacity);
}
int Domain::attach_prime(Bo& b,Profile* p){
    if(b.prime_>=0)return 0;
    drm_prime_handle request{};
    request.handle=b.handle();request.flags=DRM_CLOEXEC|DRM_RDWR;request.fd=-1;
    const int rc=call(b.slot_,p,Op::prime,slots_[b.slot_].fd,DRM_IOCTL_PRIME_HANDLE_TO_FD,&request);
    if(rc)return rc;
    if(request.fd<0)return -EPROTO;
    b.prime_=request.fd;
    return 0;
}
int Domain::sync(Bo& b,Op op,size_t view,Profile* p){
    const int fd=slots_[b.slot_].fd;
    if(op==Op::prep){
        drm_rocket_prep_bo prep{};prep.handle=b.handle();
        return call(b.slot_,p,op,fd,DRM_IOCTL_ROCKET_PREP_BO,&prep,view,b.capacity());
    }
    drm_rocket_fini_bo fini{};fini.handle=b.handle();
    return call(b.slot_,p,op,fd,DRM_IOCTL_ROCKET_FINI_BO,&fini,view,b.capacity());
}
int Domain::begin(Bo& b,Access a,size_t view,Profile* p){
    if(b.domain_!=this||!owns(b.slot_)||failed_||b.state_!=Bo::State::idle||!view||view>b.capacity()||
        (b.frozen_&&a==Access::write))return -EINVAL;
    const int rc=sync(b,Op::prep,view,p);
    if(!rc)b.state_=Bo::State::cpu;
    return rc;
}
int Domain::end(Bo& b,size_t view,Profile* p){
    if(b.domain_!=this||!owns(b.slot_)||(!threaded()&&failed_)||b.state_!=Bo::State::cpu||!view||view>b.capacity())return -EINVAL;
    const int rc=sync(b,Op::fini,view,p);
    b.state_=rc?Bo::State::invalid:Bo::State::idle;
    if(rc && owner())failed_=true; // worker failures are latched after the join
    return rc;
}
LinearPartition partition_linear(const std::vector<LinearRegion>& regions){
    need(!regions.empty() && regions.size()<=4095,"linear partition size");
    LinearPartition out;
    out.views.reserve(regions.size());
    struct Slice {size_t offset,bytes;};
    std::map<size_t,Slice> activations;
    auto append=[&](size_t role,size_t bytes){
        const auto pos=out.bytes[role];
        need(bytes && bytes%16==0 && bytes<=UINT32_MAX-(page-1)-pos,"linear partition extent");
        out.bytes[role]+=bytes;
        return pos;
    };
    for(const auto& x:regions){
        need(x.a%16==0 && x.b%16==0 && x.c%16==0,"linear partition alignment");
        auto it=activations.find(x.a);
        const size_t a=it==activations.end()?append(0,x.abytes):it->second.offset;
        if(it==activations.end())activations.emplace(x.a,Slice{a,x.abytes});
        else need(it->second.bytes==x.abytes,"inconsistent A span");
        out.views.push_back({{a,append(1,x.bbytes),append(2,x.cbytes)}});
    }
    return out;
}
Program::Program(Domain& d,Kind kind):domain_(d),kind_(kind){d.require_owner();}
void Program::seal(unsigned i,std::vector<Body> bodies,Profile* p){
    domain_.require_owner();
    const auto start=p?domain_.io_.now():0;
    need(i<segments_.size() && !segments_[i].command && !bodies.empty() && bodies.size()<=4095,"seal once per segment");
    Segment s{};
    std::vector<r::ArrayRef<uint64_t>> spans;
    std::vector<std::pair<size_t,size_t>> output_ranges;
    size_t bytes=0;
    for(auto& body:bodies){
        need(body.words.size()>=7 && body.words.size()<=260,"body length");
        for(size_t op=0;op<3;++op){
            const auto& x=body.operands[op];
            need(x.bo && x.bo->domain_==&domain_ && x.bo->slot_==i && x.bo->state_==Bo::State::idle &&
                 x.offset%16==0 && x.word_index<body.words.size()-4 &&
                 (body.words[x.word_index]&tag_mask)==tags[op],"operand binding");
            uint32_t address=0;
            const auto& bo=x.bo->mem_.bo;
            need(r::resolve_view(bo,{bo.id,x.offset,x.extent},&address)==r::Status::ok,"operand extent");
            auto& w=body.words[x.word_index];w=(w&tag_mask)|(uint64_t(address)<<16);
            if(op==2){
                need(!s.output || s.output==x.bo,"single writer BO per segment");s.output=x.bo;
                output_ranges.emplace_back(x.offset,x.offset+x.extent);
            }else if(std::find(s.operands.begin(),s.operands.end(),x.bo)==s.operands.end()){
                s.operands.push_back(x.bo);s.inputs.push_back(x.bo->handle());
            }
        }
        spans.push_back({body.words.data(),body.words.size()});
        bytes+=((body.words.size()+1)&~size_t{1})*8;
    }
    need(std::find(s.operands.begin(),s.operands.end(),s.output)==s.operands.end(),"output alias");
    std::sort(output_ranges.begin(),output_ranges.end());
    for(size_t j=1;j<output_ranges.size();++j)
        need(output_ranges[j-1].second<=output_ranges[j].first,"overlapping output ranges");
    s.command=&domain_.create(i,uint32_t(bytes));
    s.inputs.insert(s.inputs.begin(),s.command->handle());
    const bool chain=bodies.size()>1;
    const auto& b=s.command->mem_.bo;
    r::Packed packed;
    need(r::pack_job(b,{b.id,0,b.capacity},chain,{spans.data(),spans.size()},&packed)==r::Status::ok,"encode Rocket command");
    for(auto t:packed.tasks)s.tasks.push_back({t.iova,t.regcmd_count});
    const auto len=packed.words.size()*sizeof(uint64_t);
    if(p)p->translate_ns+=domain_.io_.now()-start;
    check(domain_.begin(*s.command,Access::write,len,p),"command PREP");
    std::memcpy(s.command->data(),packed.words.data(),len);
    check(domain_.end(*s.command,len,p),"command FINI");
    s.command->frozen_=true;
    check(domain_.attach_prime(*s.output,p),"writer PRIME");
    // Freeze all pointers only after moving their owning containers into place.
    auto& dest=segments_[i];dest=std::move(s);
    dest.writer=dest.output->handle();
    auto& job=dest.job;
    job.tasks=reinterpret_cast<uintptr_t>(dest.tasks.data());
    job.in_bo_handles=reinterpret_cast<uintptr_t>(dest.inputs.data());
    job.out_bo_handles=reinterpret_cast<uintptr_t>(&dest.writer);
    job.task_count=dest.tasks.size();job.task_struct_size=sizeof(drm_rocket_task);
    job.in_bo_handle_count=dest.inputs.size();job.out_bo_handle_count=1;
    job.flags=chain?DRM_ROCKET_JOB_BATCHED:0;
    dest.submit.jobs=reinterpret_cast<uintptr_t>(&job);
    dest.submit.job_count=1;dest.submit.job_struct_size=sizeof(job);
}
int Program::fresh_fence(unsigned i,Segment& s,Profile* p,int& fd){
    dma_buf_export_sync_file x{};x.flags=DMA_BUF_SYNC_READ;x.fd=-1;
    const int rc=domain_.call(i,p,Op::export_fence,s.output->prime_,DMA_BUF_IOCTL_EXPORT_SYNC_FILE,&x);
    if(rc)return rc;
    if(x.fd<0)return -EPROTO;
    fd=x.fd;return 0;
}
int Program::await(unsigned i,int fd,uint64_t deadline,Profile* p,bool& retired){
    if(p)++p->logical_waits;
    auto& io=domain_.io_;
    for(;;){
        const auto now=io.now();
        if(now>=deadline)return -ETIMEDOUT;
        const int events=measured(io,p,i,Op::wait,[&]{return io.poll(fd,deadline-now);});
        if(events==-EINTR){if(p)++p->slot[i][size_t(Op::wait)].retries;continue;}
        if(events<0)return events;
        if(events==0)return -ETIMEDOUT;
        if(events&POLLNVAL)return -EBADF;
        for(;;){
            if(io.now()>=deadline)return -ETIMEDOUT;
            sync_file_info info{};
            const int rc=domain_.call(i,p,Op::fence_info,fd,SYNC_IOC_FILE_INFO,&info);
            if(rc==-EINTR){if(p)++p->slot[i][size_t(Op::fence_info)].retries;continue;}
            if(rc)return rc;
            if(info.num_fences!=1 || !info.status)return -EPROTO;
            if(info.status<0){retired=true;return info.status;}
            if(info.status!=1 || !(events&POLLIN))return -EPROTO;
            retired=true;
            return io.now()<deadline?0:-ETIMEDOUT;
        }
    }
}
void Program::mark(Segment& s,Bo::State state){
    s.command->state_=s.output->state_=state;
    for(auto* b:s.operands)b->state_=state;
}
int Program::submit(unsigned i,uint64_t deadline,Profile* p){
    auto& io=domain_.io_;auto& s=segments_[i];
    if(s.job.flags){
        const int enabled=measured(io,p,i,Op::master,[&]{return io.chain_enabled();});
        if(enabled!=1)return enabled<0?enabled:-ESTALE;
    }
    if(io.now()>=deadline)return -ETIMEDOUT;
    auto& ctx=domain_.slots_[i];
    ctx.uncertain=true;
    mark(s,Bo::State::in_flight);
    // A failed submit is not proof that no job queued.
    return domain_.call(i,p,Op::submit,ctx.fd,DRM_IOCTL_ROCKET_SUBMIT,&s.submit);
}
int Program::retire(unsigned i,uint64_t deadline,Profile* p){
    auto& s=segments_[i];
    ScopedFd f{domain_.io_};
    bool retired=false;
    int rc=fresh_fence(i,s,p,f.fd);
    if(!rc)rc=await(i,f.fd,deadline,p,retired);
    if(retired){domain_.slots_[i].uncertain=false;mark(s,rc?Bo::State::invalid:Bo::State::idle);}
    return rc;
}
int Program::threaded_run(uint64_t deadline,Profile* p,const Domain::SlotWork& prepare,
                          const Domain::SlotWork& consume){
    if(!domain_.owner() || domain_.failed_)return -EINVAL;
    unsigned mask=0;
    for(unsigned i=0;i<segments_.size();++i)if(segments_[i].command)mask|=1u<<i;
    if(!mask)return -EINVAL;
    const int rc=domain_.dispatch(mask,p,[&](unsigned i,Profile* local){
        if(prepare)if(int e=prepare(i,local))return e;
        const auto& s=segments_[i];
        if(s.command->state_!=Bo::State::idle||s.output->state_!=Bo::State::idle||
           std::any_of(s.operands.begin(),s.operands.end(),[](auto* b){return b->state_!=Bo::State::idle;}))return -EBUSY;
        if(int e=submit(i,deadline,local))return e;
        if(int e=retire(i,deadline,local))return e;
        return consume?consume(i,local):0;
    });
    if(rc)domain_.failed_=true;
    if(p){p->segments=mask;p->kind=kind_;p->result=rc;p->mode=Mode::t3;}
    return rc;
}
int Program::run(uint64_t deadline,Profile* p){
    if(domain_.threaded())return threaded_run(deadline,p,{},{});
    if(!domain_.owner() || domain_.failed_)return -EINVAL;
    unsigned mask=0;
    auto finish=[&](int rc){if(p){p->segments=mask;p->kind=kind_;p->result=rc;}return rc;};
    for(unsigned i=0;i<segments_.size();++i){
        const auto& s=segments_[i];if(!s.command)continue;
        mask|=1u<<i;
        if(s.command->state_!=Bo::State::idle||s.output->state_!=Bo::State::idle||
            std::any_of(s.operands.begin(),s.operands.end(),[](auto* b){return b->state_!=Bo::State::idle;}))return finish(-EBUSY);
    }
    if(!mask)return finish(-EINVAL);
    unsigned submitted=0;
    int result=0;
    auto fail=[&](int rc){if(!result)result=rc;domain_.failed_=true;};

    for(unsigned i=0;i<segments_.size();++i){
        auto& s=segments_[i];if(!s.command)continue;
        const int rc=submit(i,deadline,p);
        if(rc){fail(rc);break;}
        submitted|=1u<<i;
    }
    for(unsigned i=0;i<segments_.size();++i)if(submitted&(1u<<i)){
        const int rc=retire(i,deadline,p);
        if(rc)fail(rc);
    }
    return finish(result);
}
}
