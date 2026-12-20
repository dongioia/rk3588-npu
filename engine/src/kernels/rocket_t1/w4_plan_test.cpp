// SPDX-License-Identifier: AGPL-3.0-or-later
// Exercise the real session cache and transport with an in-memory Io.
// This translation unit supplies s02_runtime instead of the archive member.
#include "s02/s02_runtime.cpp"
#define RK_NPU_S02_ATTENTION 1
#include "s02_w4_plan.hpp"
#include "s02_w4.hpp"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <cassert>
#include <mutex>
#include <thread>
using namespace rocket_t1;
using namespace rknpu2_matmul_open::detail;

namespace {
struct Fake final:Io {
    std::mutex lock;
    unsigned buffers=0, submits=0;
    std::array<const void*,3> jobs{};
    std::array<std::thread::id,3> workers{};
    std::map<unsigned,std::unique_ptr<char[]>> pages;
    int open(unsigned,unsigned slot) override {return int(10+slot);}
    int chain_enabled() override {return 1;}
    t2::npu::MappedBo allocate(int,t2::npu::Id id,uint32_t bytes) override {
        const auto h=++buffers;
        pages[h]=std::make_unique<char[]>(bytes);
        return {{id,bytes,0x100000ull+0x10000ull*h,h},{id,pages[h].get(),bytes}};
    }
    void release(int,const t2::npu::MappedBo& bo) noexcept override {
        assert(pages.erase(bo.bo.native_handle)==1);
    }
    int ioctl(int fd,unsigned long op,void* arg) override {
        std::lock_guard<std::mutex> guard(lock);
        if(op==DRM_IOCTL_ROCKET_SUBMIT){
            auto& sub=*static_cast<drm_rocket_submit*>(arg);
            const auto* j=reinterpret_cast<const drm_rocket_job*>(sub.jobs);
            assert(sub.job_count==1 && j->task_count==2 && j->flags==DRM_ROCKET_JOB_BATCHED);
            const unsigned slot=fd-10;
            assert(slot<3);
            if(jobs[slot]){
                assert(jobs[slot]==j && workers[slot]==std::this_thread::get_id());
            }
            jobs[slot]=j;
            workers[slot]=std::this_thread::get_id();
            ++submits;
            const auto out=*reinterpret_cast<const uint32_t*>(j->out_bo_handles);
            pages.at(out)[0]=char(slot+1);
            pages.at(out)[256]=char(slot+4);
        }else if(op==DRM_IOCTL_PRIME_HANDLE_TO_FD){
            static_cast<drm_prime_handle*>(arg)->fd=fd+100;
        }else if(op==DMA_BUF_IOCTL_EXPORT_SYNC_FILE){
            static_cast<dma_buf_export_sync_file*>(arg)->fd=fd+100;
        }else if(op==SYNC_IOC_FILE_INFO){
            auto& info=*static_cast<sync_file_info*>(arg);
            info.status=1;info.num_fences=1;
        }else assert(op==DRM_IOCTL_ROCKET_PREP_BO || op==DRM_IOCTL_ROCKET_FINI_BO);
        return 0;
    }
    int poll(int,uint64_t) override {return POLLIN;}
    uint64_t now() override {return ++ticks;}
    void close(int) noexcept override {}
    std::atomic<uint64_t> ticks{0};
};

struct Geometry {
    rk_npu_i4_config cfg{};
    I4InputLayout layout=I4InputLayout::Native;
    struct Wave {int k0,k,pk; size_t input_offset;};
    std::vector<Wave> waves{{0,64,64,0},{64,31,32,64}};
    std::vector<int> tiles;
    uint32_t starts[3]{0,1,2},counts[3]{1,1,1};
    explicit Geometry(unsigned n):tiles(n){
        cfg.M=2;cfg.K=95;cfg.N=64*n;cfg.npu_core_mask=(1u<<n)-1;
        if(n==2)counts[2]=0;
    }
};

// Qwen-width M=2 with three partitions, several N tiles and two K waves.
// Compare the production callbacks to the unchanged on-demand compiler.
struct Wide {
    rk_npu_i4_config cfg{};
    I4InputLayout layout=I4InputLayout::Native;
    std::vector<Geometry::Wave> waves{{0,2048,2048,0},{2048,512,512,2048}};
    std::vector<I4Tile> tiles;
    std::vector<size_t> weight_offsets;
    uint32_t starts[3]{}, counts[3]{};
    s02::W4Plan rocket_plan;
    explicit Wide(const char* mode){
        cfg.M=2;cfg.K=2560;cfg.N=9216;cfg.cpu_threads=1;
        cfg.k_tile=2048;cfg.n_tile=1024;cfg.m_tile=2;cfg.npu_core_mask=7;
        uint32_t first[3]{},length[3]{};
        tiles=i4_tiles(cfg,first,length);
        rocket_plan.begin(*this,first,length,mode);
        for(unsigned s=0;s<3;s++){
            starts[s]=weight_offsets.size();
            counts[s]=length[s]*waves.size();
            for(size_t w=0;w<waves.size();w++)for(unsigned i=0;i<length[s];i++){
                auto& t=tiles[first[s]+i];
                int pk=waves[w].pk;
                size_t weight=size_t(waves[w].k0)*cfg.N/2+size_t(t.n0)*pk/2;
                weight_offsets.push_back(weight);
                std::vector<uint64_t> body;
                assert(!make_i4_regs(t.m,pk,t.n,0x1000,0,0x4000,body));
                rocket_plan.append(s,w,t.n,weight,body);
            }
        }
        rocket_plan.seal();
    }
};

void compare_wide(const char* mode){
    Wide base("off"),planned(mode);
    float scale,inverse;
    std::vector<float> a(2560),out(9216),expected(9216),scales(9216);
    std::vector<int32_t> accum(9216),corr(9216);
    for(int i=0;i<2560;i++)a[i]=float(i%199-99);
    for(int j=0;j<9216;j++){corr[j]=j%23-11;scales[j]=0.001f*(j%17+1);}
    assert(!w4a8_scales(a.data(),false,1,2560,1,&scale,&inverse));
    W4A8Input in{a.data(),false,1,2560,&scale,&inverse,1,I4InputLayout::Native};
    W4A8Reduction red{accum.data(),corr.data(),&scale,scales.data(),out.data(),false};
    s02::W4CallState<Wide> left{base,in,red}, right{planned,in,red};
    auto ref=s02::make_w4_call(left,nullptr,0);
    auto test=s02::make_w4_call(right,nullptr,0);
    s02::LinearNativeTasks x,y;
    assert(!ref.build(ref.state,x) && !test.build(test.state,y));
    assert(!ref.plan_id && test.plan_id && !test.prepare_input(test.state));
    std::vector<int16_t> partial(9216*4);
    for(size_t j=0;j<partial.size();j++)partial[j]=int(j%1711)-855;
    s02::LinearPartials views;
    size_t off=0;
    for(unsigned s=0;s<3;s++){
        assert(x[s].size()==6 && x[s].size()==y[s].size());
        for(size_t j=0;j<x[s].size();j++){
            const auto& u=x[s][j];const auto& v=y[s][j];
            assert(u.words==v.words && u.registers==v.registers && u.a_offset==v.a_offset &&
                u.b_offset==v.b_offset && u.a_bytes==v.a_bytes && u.b_bytes==v.b_bytes &&
                u.c_bytes==v.c_bytes);
            views[s].push_back(reinterpret_cast<const std::byte*>(partial.data()+off));
            off+=u.c_bytes/2;
        }
        std::vector<std::byte> packed(2560), control(2560);
        assert(!ref.pack(ref.state,control.data(),control.size(),s));
        assert(!test.pack(test.state,packed.data(),packed.size(),s) && packed==control);
    }
    assert(off==partial.size());
    assert(!ref.reduce(ref.state,views,-1));
    expected=out;
    std::fill(out.begin(),out.end(),0);
    std::fill(accum.begin(),accum.end(),0);
    for(int s=2;s>=0;s--)assert(!test.reduce(test.state,views,s));
    assert(expected.front()!=0 && !std::memcmp(expected.data(),out.data(),out.size()*sizeof(float)));
}

struct Case {
    s02::W4Plan plan;
    Geometry g;
    unsigned builds=0;
    std::vector<std::byte> weights,reference;
    W4A8Input input;
    float scale=0, inverse=0;
    std::atomic<unsigned> seen{0};
    Case(unsigned n,const char* mode):g(n),weights(n*3072),reference(96){
        plan.begin(g,g.starts,g.counts,mode);
        for(unsigned s=0;s<n;s++){
            for(unsigned w=0;w<2;w++){
                std::vector<uint64_t> words;
                assert(!make_i4_regs(2,g.waves[w].pk,64,0x1000,0x2000,0x3000,words));
                plan.append(s,w,64,s*3072+w*2048,words);
            }
        }
        plan.seal();
        assert(plan.id() && plan.bytes()==96);
        for(unsigned s=0;s<n;s++){
            assert(plan.first(s)==s);
            for(unsigned w=0;w<2;w++){
                const auto& t=plan.tasks()[s][w];
                std::vector<uint64_t> expected;
                assert(!make_i4_regs(2,g.waves[w].pk,64,0,0,0,expected));
                expected.insert(expected.end(),{0,0x0101000000000014ull,0x0041000000000000ull,0x00810000000d0008ull});
                assert(t.words==expected && t.b_offset==s*3072+w*2048);
            }
        }
    }
    void token(float* a){
        assert(!w4a8_scales(a,false,1,95,1,&scale,&inverse));
        input={a,false,1,95,&scale,&inverse,1,I4InputLayout::Native};
        for(auto& w:g.waves){
            rk_npu_i4_input_tile t{0,2,w.k0,w.k,w.pk,
                reinterpret_cast<uint8_t*>(reference.data()+w.input_offset),uint64_t(w.pk)};
            assert(!w4a8_pack(&input,&t));
        }
    }
};

void exercise(unsigned n,const char* mode,bool parallel){
    Case c(n,mode);
    auto fake=std::make_unique<Fake>();
    auto& io=*fake;
    s02::engine=std::make_unique<s02::Engine>("");
    s02::engine->io=std::move(fake);
    const unsigned mask=(1u<<n)-1;
    s02::NativeKey key{&c,0x10000,1,0,mask};
    s02::NativeCall call{&c,
        [](void* data,s02::LinearNativeTasks& tasks){
            auto& c=*static_cast<Case*>(data);
            ++c.builds;
            tasks=c.plan.tasks();
            return 0;
        },
        [](void* data,std::byte* dst,size_t len,unsigned s){
            auto& c=*static_cast<Case*>(data);
            int rc=c.plan.pack(c.input,dst,len,s);
            assert(!rc && len==c.reference.size() && !std::memcmp(dst,c.reference.data(),len));
            return rc;
        },
        [](void* data,const s02::LinearPartials& views,int only){
            auto& c=*static_cast<Case*>(data);
            for(unsigned s=0;s<c.g.tiles.size();s++)if(only<0 || unsigned(only)==s){
                assert(views[s].size()==2 && views[s][0][0]==std::byte(s+1) && views[s][1][0]==std::byte(s+4));
                c.seen.fetch_or(1u<<s);
            }
            return 0;
        },c.weights.data(),c.weights.size(),0,nullptr,true,c.plan.id(),
        [](void* data){auto& c=*static_cast<Case*>(data);return c.plan.prepare_input(c.input);}};
    float a[95];
    std::vector<std::byte> previous;
    for(int step=0;step<4;step++){
        for(int i=0;i<95;i++)a[i]=float((i*31+step*17)%137-68);
        c.token(a);
        assert(previous!=c.reference);
        previous=c.reference;
        c.seen=0;
        assert(!s02::native_linear(key,call,1000000000));
        assert(c.seen==mask && c.builds==1 && io.buffers==n*4 && io.submits==n*(step+1));
        for(unsigned i=1;i<n;i++)assert((io.workers[0]!=io.workers[i])==parallel);
        call.slotwise_reduce=!call.slotwise_reduce;
    }
    assert(c.plan.pack(c.input,c.reference.data(),95,0)!=0);
    assert(c.plan.pack(c.input,c.reference.data(),96,n)!=0);
    ++call.plan_id;
    assert(s02::native_linear(key,call,1000000000)!=0);
    assert(s02::native_linear(key,call,1000000000)!=0 && io.submits==4*n);
    s02::close_native();
}
}
int main(){
    const bool parallel=Settings::from_env().mode==Mode::t3;
    for(auto mode:{"direct","shared"})compare_wide(mode);
    for(unsigned n:{2u,3u})for(auto mode:{"direct","shared"})exercise(n,mode,parallel);
    for(int i=0;i<5;i++){
        Geometry g(3);
        if(i==0)g.starts[1]=0;
        if(i==1)g.waves[1].input_offset=32;
        s02::W4Plan plan;
        bool rejected=false;
        try{
            plan.begin(g,g.starts,g.counts,i==2?"invalid":"direct");
            if(i==3)plan.append(0,0,64,0,{0});
            if(i==4)plan.seal();
        }catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    }
    std::printf("W4 %s direct/shared 2/3 slots, 4 inputs, reuse and rejection OK\n",parallel?"T3":"T1");
}
