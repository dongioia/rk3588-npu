// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "transport.hpp"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <map>
#include <mutex>
#include <time.h>

namespace s02 {
// Device-free S02 fixture. Resolve operands from actual sealed commands and
// validate that they belong to that submit's context and handle lists.
class AttentionFixture final : public rocket_t1::Io {
    struct Page { uint32_t base,size; std::unique_ptr<uint16_t[]> data; bool leased=false; };
    using Key=std::pair<int,uint32_t>;
    std::map<Key,Page> pages_;
    std::map<int,Key> prime_,fence_;
    std::map<Key,bool> pending_;
    std::array<uint64_t,3> next_{{0x10000,0x10000,0x10000}};
    uint32_t handle_=0;
    int fd_=100;
    std::mutex mutex_;
    static void require(bool ok){if(!ok)throw std::invalid_argument("S02 attention fixture binding");}
    uint16_t* resolve(Key key,uint64_t base,size_t size){
        auto& p=pages_.at(key);
        require(!p.leased && base>=p.base && base-p.base<=p.size && size<=p.size-(base-p.base));
        return p.data.get()+(base-p.base)/2;
    }
    void execute(int fd,const drm_rocket_job& job){
        const auto* inputs=reinterpret_cast<const uint32_t*>(job.in_bo_handles);
        const auto* tasks=reinterpret_cast<const drm_rocket_task*>(job.tasks);
        const Key output{fd,*reinterpret_cast<const uint32_t*>(job.out_bo_handles)};
        require(job.task_count && job.in_bo_handle_count==3 && job.out_bo_handle_count==1 && !pending_.count(output));
        for(unsigned i=0;i<job.task_count;++i){
            auto* cmd=resolve({fd,inputs[0]},tasks[i].regcmd,size_t(tasks[i].regcmd_count)*8);
            const auto reg=[&](uint16_t tag,uint16_t addr){
                for(unsigned w=0;w<tasks[i].regcmd_count;++w){
                    uint64_t x;std::memcpy(&x,cmd+4*w,8);
                    if(uint16_t(x>>48)==tag && uint16_t(x)==addr)return uint32_t(x>>16);
                }
                throw std::invalid_argument("S02 attention fixture missing register");
            };
            const unsigned m=reg(0x201,0x102c), k=reg(0x201,0x1034)/2, n=(reg(0x1001,0x403c)&0xffff)+1;
            require(m && m<=128 && k && k<=4096 && k%32==0 && n<=4096 && n%16==0);
            const auto* a=resolve({fd,inputs[1]},reg(0x201,0x1070),size_t(m)*k*2);
            const auto* b=resolve({fd,inputs[2]},reg(0x201,0x1110),size_t(k)*n*2);
            auto* c=resolve(output,reg(0x1001,0x4020),size_t(m)*n*2);
            const auto at=[m](unsigned row,unsigned ch){return (size_t(ch/8)*m+row)*8+ch%8;};
            // Standalone numerical fixture, not a claim about NPU accumulators.
            // Widen FP16, accumulate in binary64, narrow through binary32.
            for(unsigned ch=0;ch<n;++ch)for(unsigned row=0;row<m;++row){
                double sum=0;
                for(unsigned x=0;x<k;++x){
                    const size_t bi=((size_t(ch/16)*(k/32)+x/32)*16+ch%16)*32+x%32;
                    sum+=double(rknpu2_matmul_open::attention::widen(a[at(row,x)]))*
                         double(rknpu2_matmul_open::attention::widen(b[bi]));
                }
                c[at(row,ch)]=rknpu2_matmul_open::attention::half(float(sum));
            }
        }
        pending_.emplace(output,false);
    }
public:
    int open(unsigned,unsigned slot)override{return int(slot)+10;}
    int chain_enabled()override{return 1;}
    t2::npu::MappedBo allocate(int fd,t2::npu::Id id,uint32_t size)override{
        std::lock_guard lock(mutex_);
        auto& next=next_.at(size_t(fd-10));
        require(size && next+size<=UINT32_MAX);
        auto data=std::make_unique<uint16_t[]>(size/2);
        auto* ptr=data.get();
        const auto base=uint32_t(next),handle=++handle_;
        pages_.emplace(Key{fd,handle},Page{base,size,std::move(data)});next+=size;
        return {{id,size,base,handle},{id,ptr,size}};
    }
    void release(int fd,const t2::npu::MappedBo& b)noexcept override{
        std::lock_guard lock(mutex_);pages_.erase({fd,b.bo.native_handle});
    }
    int ioctl(int fd,unsigned long op,void* data)override{
        std::lock_guard lock(mutex_);
        try {
            if(op==DRM_IOCTL_ROCKET_PREP_BO){
                const Key key{fd,static_cast<drm_rocket_prep_bo*>(data)->handle};
                auto& p=pages_.at(key);require(!p.leased && !pending_.count(key));p.leased=true;
            }else if(op==DRM_IOCTL_ROCKET_FINI_BO){
                auto& p=pages_.at({fd,static_cast<drm_rocket_fini_bo*>(data)->handle});require(p.leased);p.leased=false;
            }else if(op==DRM_IOCTL_PRIME_HANDLE_TO_FD){
                auto& p=*static_cast<drm_prime_handle*>(data);const Key key{fd,p.handle};
                require(pages_.count(key));p.fd=++fd_;prime_.emplace(p.fd,key);
            }else if(op==DRM_IOCTL_ROCKET_SUBMIT){
                const auto& p=*static_cast<drm_rocket_submit*>(data);
                require(p.job_count==1 && p.job_struct_size==sizeof(drm_rocket_job));
                execute(fd,*reinterpret_cast<const drm_rocket_job*>(p.jobs));
            }else if(op==DMA_BUF_IOCTL_EXPORT_SYNC_FILE){
                auto& p=*static_cast<dma_buf_export_sync_file*>(data);const auto key=prime_.at(fd);
                require(pending_.count(key) && !pending_.at(key));pending_.at(key)=true;p.fd=++fd_;fence_.emplace(p.fd,key);
            }else if(op==SYNC_IOC_FILE_INFO){
                auto& p=*static_cast<sync_file_info*>(data);require(pending_.erase(fence_.at(fd))==1);
                p.status=1;p.num_fences=1;
            }else return -ENOTTY;
            return 0;
        }catch(const std::exception& e){std::fprintf(stderr,"S02_ATTENTION_FIXTURE_ERROR %s\n",e.what());return -EINVAL;}
    }
    int poll(int fd,uint64_t ns)override{
        std::lock_guard lock(mutex_);return ns && fence_.count(fd)?POLLIN:-EINVAL;
    }
    uint64_t now()override{
        timespec ts{};return ::clock_gettime(CLOCK_MONOTONIC,&ts)?UINT64_MAX:uint64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
    }
    void close(int fd)noexcept override{
        std::lock_guard lock(mutex_);prime_.erase(fd);fence_.erase(fd);
    }
};
} // namespace s02
