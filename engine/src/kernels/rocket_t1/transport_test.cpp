// SPDX-License-Identifier: AGPL-3.0-or-later
#include "transport.hpp"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace rocket_t1;
struct TestIo final : Io {
    struct Pending { int drm; uint32_t handle; };
    std::vector<unsigned long> ops;
    std::map<int,Pending> prime, fence;
    std::map<std::pair<int,uint32_t>,std::unique_ptr<char[]>> pages;
    std::vector<Pending> jobs;
    std::array<const void*,3> wire_addresses{};
    int complete=0;
    int next_fd=1000, polls=0, fence_status=1;
    uint32_t h=0;
    bool interrupt_poll=false, interrupt_info=false;
    int open(unsigned d,unsigned s) override {return 10+int(d)*3+int(s);}
    int chain_enabled() override {return 1;}
    t2::npu::MappedBo allocate(int fd,t2::npu::Id id,uint32_t size) override {
        const auto handle=++h;
        const auto base=uint64_t(0x100000)+uint64_t(handle)*0x10000;
        auto page=std::make_unique<char[]>(size);
        auto* p=page.get(); pages[{fd,handle}]=std::move(page);
        return {{id,size,base,handle},{id,p,size}};
    }
    void release(int fd,const t2::npu::MappedBo& bo) noexcept override {
        assert(pages.erase({fd,bo.bo.native_handle})==1);
    }
    int ioctl(int fd,unsigned long code,void* p) override {
        ops.push_back(code);
        if(code==DRM_IOCTL_PRIME_HANDLE_TO_FD){
            auto& r=*static_cast<drm_prime_handle*>(p);
            assert(pages.count({fd,r.handle}));r.fd=++next_fd;prime.emplace(r.fd,Pending{fd,r.handle});
        }else if(code==DRM_IOCTL_ROCKET_SUBMIT){
            const auto& r=*static_cast<drm_rocket_submit*>(p);
            assert(r.job_count==1 && r.job_struct_size==sizeof(drm_rocket_job));
            const auto& j=*reinterpret_cast<const drm_rocket_job*>(r.jobs);
            assert(j.task_count==1 && j.in_bo_handle_count==3 && j.out_bo_handle_count==1);
            const auto* in=reinterpret_cast<const uint32_t*>(j.in_bo_handles);
            for(unsigned i=0;i<3;++i)assert(pages.count({fd,in[i]}));
            const auto out=*reinterpret_cast<const uint32_t*>(j.out_bo_handles);
            const auto& t=*reinterpret_cast<const drm_rocket_task*>(j.tasks);
            assert(t.regcmd==uint64_t(0x100000)+uint64_t(in[0])*0x10000);
            assert(pages.count({fd,out})); jobs.push_back({fd,out});
            auto& prior=wire_addresses.at(size_t(fd-49));
            if(prior)assert(prior==&j);
            else prior=&j;
        }else if(code==DMA_BUF_IOCTL_EXPORT_SYNC_FILE){
            assert(jobs.size()>=3);
            auto& r=*static_cast<dma_buf_export_sync_file*>(p);
            assert(r.flags==DMA_BUF_SYNC_READ);
            const auto target=prime.at(fd);
            bool found=false;
            for(auto j:jobs)if(j.drm==target.drm&&j.handle==target.handle)found=true;
            assert(found); r.fd=++next_fd; fence.emplace(r.fd,target);
        }else if(code==SYNC_IOC_FILE_INFO){
            assert(fence.count(fd));
            if(interrupt_info){interrupt_info=false;return -EINTR;}
            auto& r=*static_cast<sync_file_info*>(p);r.status=fence_status;r.num_fences=1;
            ++complete;
            const auto output=fence.at(fd);
            if(fence_status==1)pages.at({output.drm,output.handle})[0]=char(output.drm-48);
        }else if(code==DRM_IOCTL_ROCKET_PREP_BO){
            const auto& r=*static_cast<drm_rocket_prep_bo*>(p);
            assert(pages.count({fd,r.handle}) && !r.timeout_ns);
            for(auto j:jobs)if(j.drm==fd&&j.handle==r.handle)assert(complete==3);
        }else if(code==DRM_IOCTL_ROCKET_FINI_BO){
            assert(pages.count({fd,static_cast<drm_rocket_fini_bo*>(p)->handle}));
        }else assert(false);
        return 0;
    }
    int poll(int fd,uint64_t remaining) override {
        assert(fence.count(fd)&&remaining>0); ++polls;
        if(interrupt_poll){interrupt_poll=false;return -EINTR;}
        return POLLIN;
    }
    uint64_t now() override {return ++clock;}
    void close(int fd) noexcept override {prime.erase(fd);fence.erase(fd);}
    uint64_t clock=0;
};

int main(){
    ::unsetenv("RK_NPU_ROCKET_MODE");
    ::unsetenv("RK_NPU_ROCKET_PROFILE");
    assert(Settings::from_env().mode==Mode::t1 && !Settings::from_env().profile);
    ::setenv("RK_NPU_ROCKET_MODE","T3",1);
    ::setenv("RK_NPU_ROCKET_PROFILE","1",1);
    assert(Settings::from_env().mode==Mode::t3 && Settings::from_env().profile);
    ::setenv("RK_NPU_ROCKET_MODE","wrong",1);
    bool invalid_setting=false;
    try{(void)Settings::from_env();}catch(const std::invalid_argument&){invalid_setting=true;}
    assert(invalid_setting);
    // V8-08: A is shared within one segment, B and C are compact local slices.
    const auto layout=partition_linear({{0,256,1024,32,128,64},{0,512,1088,32,128,64},
                                       {32,1024,2048,32,128,64}});
    assert((layout.bytes==std::array<size_t,3>{64,384,192}));
    assert((layout.views[0].offset==std::array<size_t,3>{0,0,0}));
    assert((layout.views[1].offset==std::array<size_t,3>{0,128,64}));
    assert((layout.views[2].offset==std::array<size_t,3>{32,256,128}));
    TestIo io;
    {
        Domain domain(io,13);
        std::array<Bo*,3> a{},b{},c{};
        Program program(domain,Kind::linear);
        for(unsigned i=0;i<3;++i){
            a[i]=&domain.create(i,4096); b[i]=&domain.create(i,4096); c[i]=&domain.create(i,4096);
            const auto w=[](uint16_t tag,uint16_t reg){return uint64_t(tag)<<48|reg;};
            program.seal(i,{{{w(0x201,0x1070),w(0x201,0x1110),w(0x1001,0x4020),0,w(0x101,0x14),w(0x41,0),w(0x81,8)|(13ull<<16)},
                {{{a[i],0,64,0},{b[i],0,64,1},{c[i],0,64,2}}}}});
        }
        assert(io.prime.size()==3);
        auto inputs=[&](Profile* p){
            for(unsigned i=0;i<3;++i){
                assert(domain.begin(*a[i],Access::write,64,p)==0);
                assert(a[i]->data()==io.pages.at({49+int(i),a[i]->handle()}).get());
                static_cast<char*>(a[i]->data())[0]=char(i+1);
                assert(domain.end(*a[i],64,p)==0);
            }
        };
        auto outputs=[&](Profile* p){
            for(unsigned i=0;i<3;++i){
                assert(domain.begin(*c[i],Access::read,64,p)==0);
                assert(static_cast<char*>(c[i]->data())[0]==char(i+1));
                assert(domain.end(*c[i],64,p)==0);
            }
        };
        auto reset=[&]{io.ops.clear();io.jobs.clear();io.polls=io.complete=0;};
        for(int n=0;n<2;++n){
            reset();
            Profile p;
            p.segments=7;
            inputs(&p);assert(program.run(io.clock+500,&p)==0);outputs(&p);
            assert(io.ops.size()==21 && p.total_ioctls()==21 && p.cap_bytes()==49152 && p.logical_waits==3);
            assert(io.polls==3 && io.fence.empty() && io.prime.size()==3);
            for(auto op:io.ops)assert(op!=DRM_IOCTL_PRIME_HANDLE_TO_FD);
            std::printf("emulated resident: ioctl=%zu adapter_baseline=24 polls=%d sync_cap=%llu\n",io.ops.size(),io.polls,(unsigned long long)p.cap_bytes());
        }
        reset();
        io.interrupt_info=true;io.interrupt_poll=true;
        inputs(nullptr);assert(program.run(io.clock+500,nullptr)==0);outputs(nullptr);
        assert(io.polls==4 && io.ops.size()==22 && io.fence.empty());
        reset();
        io.fence_status=-EIO;
        inputs(nullptr);assert(program.run(io.clock+500,nullptr)==-EIO);
        assert(io.polls==3 && io.fence.empty());
        assert(domain.begin(*c[0],Access::read,64,nullptr)!=0);
    }
    assert(io.pages.empty()&&io.prime.empty());
    std::puts("PASS: settings, local partition, direct mapping, immutable wire, PRIME reuse, full-sync vector, EINTR and failed writer");
}
