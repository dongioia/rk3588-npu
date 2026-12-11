// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rocket_linux.hpp"
#include "call_profile.hpp"
#include "../../../extra/rocket_wait_bo.h"
#include <sched.h>
#include <cstdio>
#include <cstdlib>
#include <drm/rocket_accel.h>
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace t2::npu {
thread_local bool s04_profile = false;
int s04_prime(int drm, uint32_t handle);
int s04_capture(int drm, uint32_t handle, int cached, bool spin);
namespace { thread_local bool s04_spin = false; }
namespace { thread_local bool n4q_direct = false; }

static thread_local uint64_t v812_poll_wall_ns=0;
bool v10_prefill_poll=false; // Set before the prefill executor threads are created.
static std::atomic<uint64_t> v10_poll_wall_ns{0};
extern "C" uint64_t rk_npu_v8_12_poll_wall_ns() {
    return v10_prefill_poll?v10_poll_wall_ns.load(std::memory_order_relaxed):v812_poll_wall_ns;
}
namespace {
constexpr uint64_t ns_per_sec=1000000000;
constexpr uint32_t page=4096;
constexpr Result good{Status::ok,0},invalid{Status::invalid,-EINVAL};
int sys_ioctl(void*,int fd,unsigned long op,void* arg) {
    namespace cp=call_profile;
    const auto invoke=[&] {return ::ioctl(fd,op,arg)<0?-errno:0;};
    auto* row=cp::active;
    if(!row)return invoke();
    if(op==DRM_IOCTL_ROCKET_SUBMIT) {
        if(auto* job=cp::current) {
            job->submit_fd=fd;
            const auto& wire=*static_cast<const drm_rocket_submit*>(arg);
            if(wire.job_count==1 && wire.job_struct_size==sizeof(drm_rocket_job) && wire.jobs) {
                const auto& one=*reinterpret_cast<const drm_rocket_job*>(uintptr_t(wire.jobs));
                if(one.out_bo_handle_count==1 && one.out_bo_handles)
                    job->submit_handle=*reinterpret_cast<const uint32_t*>(uintptr_t(one.out_bo_handles));
            }
        }
    }
    if (!s04_profile) return invoke();
    using R=cp::Row;
    auto field=&R::unknown;
    auto span=&R::fence_ioctl_ns;
    switch(op) {
    case DRM_IOCTL_ROCKET_SUBMIT: field=&R::submits; span=&R::submit_ioctl_ns; break;
    case DRM_IOCTL_ROCKET_PREP_BO: field=&R::prep; span=&R::bo_ioctl_ns; break;
    case DRM_IOCTL_ROCKET_FINI_BO: field=&R::fini; span=&R::bo_ioctl_ns; break;
    case DRM_IOCTL_PRIME_HANDLE_TO_FD: field=&R::prime; break;
    case DMA_BUF_IOCTL_EXPORT_SYNC_FILE: field=&R::export_fence; break;
    case SYNC_IOC_FILE_INFO: field=&R::fence_info; break;
    }
    ++(row->*field);
    const int rc=cp::measure(span,invoke);
    if(rc) ++row->fence_info_ok; // any failed native ioctl attempt
    return rc;
}
int close_gem(int fd,uint32_t handle) {
    drm_gem_close request{};request.handle=handle;
    return sys_ioctl(nullptr,fd,DRM_IOCTL_GEM_CLOSE,&request);
}
int read_master_raw() {
    const int fd=::open("/sys/module/rocket/parameters/rocket_batch_submit",O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if(fd<0)return -errno;
    char text[8]{};
    const auto n=::read(fd,text,sizeof(text));const int saved=errno;
    ::close(fd);
    if(n<0)return -saved;
    if(n!=2||text[1]!='\n'||(text[0]!='0'&&text[0]!='1'))return -EPROTO;
    return text[0]-'0';
}
int read_master(void*) {
    return call_profile::measure(&call_profile::Row::master_ns,read_master_raw);
}
int remaining(uint64_t cutoff,timespec& span) {
    timespec cur{};
    if(clock_gettime(CLOCK_MONOTONIC,&cur)<0)return -errno;
    constexpr auto max=std::numeric_limits<uint64_t>::max();
    if(cur.tv_sec<0||uint64_t(cur.tv_sec)>max/ns_per_sec)return -EOVERFLOW;
    const uint64_t elapsed=uint64_t(cur.tv_sec)*ns_per_sec;
    if(uint64_t(cur.tv_nsec)>max-elapsed)return -EOVERFLOW;
    const uint64_t now=elapsed+uint64_t(cur.tv_nsec);
    if(now>=cutoff)return -ETIMEDOUT;
    const uint64_t left=cutoff-now;
    span={static_cast<time_t>(left/ns_per_sec),static_cast<long>(left%ns_per_sec)};
    return 0;
}
int prime_writer(int drm,uint32_t handle) {
    drm_prime_handle prime{};prime.handle=handle;prime.flags=DRM_CLOEXEC|DRM_RDWR;prime.fd=-1;
    if(const int rc=sys_ioctl(nullptr,drm,DRM_IOCTL_PRIME_HANDLE_TO_FD,&prime);rc)return rc;
    return prime.fd<0 ? -EPROTO : prime.fd;
}
int export_writer(int drm,uint32_t handle,int cached=-1) {
    auto* trace=call_profile::current;
    if(!trace||trace->submit_fd!=drm||trace->submit_handle!=handle||trace->fence_fd>=0)return -EPROTO;
    const int prime=cached>=0 ? cached : prime_writer(drm,handle);
    if(prime<0)return prime;
    dma_buf_export_sync_file fence{};fence.flags=DMA_BUF_SYNC_READ;fence.fd=-1; // READ captures writers only
    const int exported=sys_ioctl(nullptr,prime,DMA_BUF_IOCTL_EXPORT_SYNC_FILE,&fence);
    trace->export_drm_fd=drm;trace->export_handle=handle;
    trace->fence_fd=fence.fd;trace->export_end=call_profile::now();
    if(cached<0) ::close(prime);
    if(exported)return exported;
    if(fence.fd<0)return -EPROTO;
    return 0;
}
int wait_writer(void*,int drm,uint32_t handle,uint64_t cutoff) {
    auto* trace=call_profile::current;
    if(n4q_direct) {
        n4q_direct=false;
        if(!trace||trace->submit_fd!=drm||trace->submit_handle!=handle||trace->fence_fd>=0)return -EPROTO;
        trace->wait_drm_fd=drm;trace->wait_handle=handle;
        trace->cpu_wait_start=::sched_getcpu();
        drm_rocket_wait_bo_status req{handle,0,cutoff};
        int rc;
        do {
            timespec span{};
            rc=remaining(cutoff,span);
            if(!rc) rc=sys_ioctl(nullptr,drm,DRM_IOCTL_ROCKET_WAIT_BO_STATUS,&req);
        } while(rc==-EINTR);
        trace->cpu_wait_return=::sched_getcpu();
        return rc;
    }
    if(!trace||trace->export_drm_fd!=drm||trace->export_handle!=handle||trace->fence_fd<0)return -EPROTO;
    trace->wait_drm_fd=drm;trace->wait_handle=handle;
    const int fence_fd=trace->fence_fd;
    timespec span{};
    int result;
    bool may_spin=s04_spin;
    for (;;) {
        result=remaining(cutoff,span);
        if(result)break;
        pollfd p{fence_fd,POLLIN,0};
        if(auto* row=call_profile::active)++row->polls;
        const int cpu_start=::sched_getcpu();
        const auto begin=call_profile::now();
        int nr=0;
        if(may_spin) {
            may_spin=false;
            const auto limit=std::min(cutoff,begin+300000);
            while(call_profile::now()<limit) {
                nr=::poll(&p,1,0);
                ++trace->spin_probes;
                if(nr) break;
            }
        }
        if(!nr) {
            if(may_spin) {
            may_spin=false;
                result=remaining(cutoff,span);
                if(result) break;
            }
            nr=::ppoll(&p,1,&span,nullptr);
            ++trace->blocking_calls;
        }
        const int poll_error=nr<0?errno:0;
        const auto end=call_profile::now();
        const int cpu_return=::sched_getcpu();
        if(trace) {
            trace->poll_begin=begin;trace->poll_end=end;++trace->polls;
            trace->cpu_wait_start=cpu_start;trace->cpu_wait_return=cpu_return;
        }
        v812_poll_wall_ns+=end-begin;
        if(v10_prefill_poll)v10_poll_wall_ns.fetch_add(end-begin,std::memory_order_relaxed);
        if(auto* row=call_profile::active)row->poll_ns+=end-begin;
        if(nr<0 && poll_error==EINTR)continue;
        if(nr<0){result=-poll_error;break;}
        if(nr==0){result=-ETIMEDOUT;break;}
        if(p.revents&POLLNVAL){result=-EBADF;break;}
        sync_file_info info{};
        result=sys_ioctl(nullptr,fence_fd,SYNC_IOC_FILE_INFO,&info);
        if(result==-EINTR)continue;
        if(result)break;
        if(info.status<0){result=info.status;break;}
        if(info.status!=1||!info.num_fences||!(p.revents&POLLIN)){result=-EPROTO;break;}
        if(info.num_fences!=1){result=-EPROTO;break;}
        result=remaining(cutoff,span);
        break;
    }
    ::close(fence_fd);
    return result;
}
}

int open_rocket_node(const char* path,Abi abi) {
    constexpr char prefix[]="/dev/accel/accel";
    if(!path||std::strncmp(path,prefix,sizeof(prefix)-1)!=0||(abi!=Abi::rocket_legacy&&abi!=Abi::rocket_1_1))return -EINVAL;
    const char* number=path+sizeof(prefix)-1;
    auto len=std::strlen(number);if(!len||len>5||std::strspn(number,"0123456789")!=len)return -EINVAL;
    const int fd=::open(path,O_RDWR|O_CLOEXEC|O_NOFOLLOW);
    if(fd<0)return -errno;
    char name[16]{};drm_version v{};v.name=name;v.name_len=sizeof(name);
    int rc=sys_ioctl(nullptr,fd,DRM_IOCTL_VERSION,&v);
    if(!rc&&(v.name_len!=6||std::memcmp(name,"rocket",6)!=0))rc=-ENODEV;
    if(!rc&&(v.version_major!=1||v.version_minor!=(abi==Abi::rocket_1_1?1:0)))rc=-EPROTO;
    if(rc){::close(fd);return rc;}
    return fd;
}

Result create_mapped_rocket_bo(int fd,Id id,uint32_t bytes,MappedBo* out) {
    if(fd<0||!out||!bytes||bytes>UINT32_MAX-(page-1))return invalid;
    const uint32_t capacity=(bytes+page-1)&~(page-1);
    drm_rocket_create_bo req{};req.size=capacity;
    if(const int rc=sys_ioctl(nullptr,fd,DRM_IOCTL_ROCKET_CREATE_BO,&req);rc)return {Status::native_failure,rc};
    Bo bo{id,capacity,req.dma_address,req.handle};uint32_t unused=0;
    if(req.size!=capacity||req.offset%page||req.offset>uint64_t(std::numeric_limits<off_t>::max())||
       resolve_view(bo,{id,0,capacity},&unused)!=Status::ok) {
        if(req.handle)close_gem(fd,req.handle);
        return {Status::native_failure,-EPROTO};
    }
    void* va=::mmap(nullptr,capacity,PROT_READ|PROT_WRITE,MAP_SHARED,fd,static_cast<off_t>(req.offset));
    if(va==MAP_FAILED){const int native=-errno;close_gem(fd,req.handle);return {Status::native_failure,native};}
    *out={bo,{id,va,capacity}};return good;
}

Result destroy_idle_mapped_rocket_bo(int fd,const MappedBo& bo) {
    uint32_t unused=0;
    if(fd<0||!bo.map.addr||bo.map.actual_bytes!=bo.bo.capacity||
       resolve_view(bo.bo,{bo.map.base,0,bo.map.actual_bytes},&unused)!=Status::ok)return invalid;
    if(::munmap(bo.map.addr,bo.map.actual_bytes)<0)return {Status::native_failure,-errno};
    if(const int rc=close_gem(fd,bo.bo.native_handle);rc)return {Status::native_failure,rc};
    return good;
}

RocketIo linux_rocket_io(){return {sys_ioctl,read_master,wait_writer};}
int capture_output_writer(int drm,uint32_t handle){s04_spin=false;return export_writer(drm,handle);}
int s04_prime(int drm,uint32_t handle){return prime_writer(drm,handle);}
void n4q_arm_direct_wait(){n4q_direct=true;}
int s04_capture(int drm,uint32_t handle,int cached,bool spin){
    s04_spin=spin;
    return export_writer(drm,handle,cached);
}
}
int call_profile::capture_writer(int drm,uint32_t handle){return t2::npu::capture_output_writer(drm,handle);}
