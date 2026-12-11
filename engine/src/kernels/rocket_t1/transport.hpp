// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "rocket_linux.hpp"
#include <drm/rocket_accel.h>
#include <poll.h>
#include <array>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace rocket_t1 {
enum class Mode { t1, t3 };
enum class Kind { linear, qk, pv };
enum class Access { read, write };
enum class Op { prep, fini, submit, prime, export_fence, fence_info, wait, master, count };
struct Metric {
    uint64_t attempts=0, successes=0, retries=0, ns=0, view=0, capacity=0;
    int last_error=0;
};
struct Profile {
    Mode mode=Mode::t1;
    std::array<std::array<Metric,size_t(Op::count)>,3> slot{};
    uint64_t call_id=0, pack_ns=0, reduce_ns=0, translate_ns=0, logical_waits=0;
    unsigned segments=0;
    Kind kind=Kind::linear;
    int result=0;
    uint64_t total_ioctls() const noexcept;
    uint64_t cap_bytes() const noexcept;
    // Invoke after CPU readers have FINI'ed; setup must use a separate record.
    void emit(FILE*) const;
};
struct Settings {
    Mode mode;
    bool profile;
    static Settings from_env();
};

// This seam is the syscall boundary, not an alternative execution path.
struct Io {
    virtual ~Io()=default;
    virtual int open(unsigned domain,unsigned segment)=0;
    virtual int chain_enabled()=0;
    virtual t2::npu::MappedBo allocate(int fd,t2::npu::Id id,uint32_t bytes)=0;
    virtual void release(int fd,const t2::npu::MappedBo&) noexcept=0;
    virtual int ioctl(int fd,unsigned long request,void*)=0; // 0 or -errno
    virtual int poll(int fd,uint64_t timeout_ns)=0; // revents, 0 on timeout, or -errno
    virtual uint64_t now()=0;
    virtual void close(int fd) noexcept=0;
};
std::unique_ptr<Io> linux_io(std::string path);

class Domain;
class Program;
class Bo {
    friend class Domain;
    friend class Program;
    enum class State { idle, cpu, in_flight, invalid };
    Domain* domain_{};
    unsigned slot_{};
    t2::npu::MappedBo mem_{};
    State state_=State::idle;
    int prime_=-1;
    bool frozen_=false;
public:
    Bo()=default;
    Bo(const Bo&)=delete;
    Bo& operator=(const Bo&)=delete;
    void* data() const noexcept { return mem_.map.addr; }
    uint32_t handle() const noexcept { return mem_.bo.native_handle; }
    uint64_t capacity() const noexcept { return mem_.bo.capacity; }
    uint64_t iova() const noexcept { return mem_.bo.iova; }
};

class Domain {
    friend class Program;
    struct Context {
        int fd=-1;
        uint64_t generation=0, allocation=0;
        bool uncertain=false;
        std::vector<std::unique_ptr<Bo>> bos;
    };
    Io& io_;
    unsigned id_;
    std::thread::id thread_;
    std::array<Context,3> slots_;
    bool failed_=false;
    struct Worker;
    std::array<std::unique_ptr<Worker>,3> workers_;
    void require_owner() const;
    bool owner() const noexcept;
    bool owns(unsigned) const noexcept;
    int call(unsigned slot,Profile*,Op,int fd,unsigned long,void*,size_t=0,size_t=0);
    int attach_prime(Bo&,Profile*);
    int sync(Bo&,Op,size_t,Profile*);
public:
    Domain(Io&,unsigned id,Mode mode=Mode::t1);
    Domain(const Domain&)=delete;
    Domain& operator=(const Domain&)=delete;
    ~Domain();
    Bo& create(unsigned slot,uint32_t bytes);
    int begin(Bo&,Access,size_t view,Profile*);
    int end(Bo&,size_t view,Profile*);
    using SlotWork=std::function<int(unsigned,Profile*)>;
    bool threaded() const noexcept { return bool(workers_[0]); }
    // Coordinator-only, synchronous. All scheduled slots finish before return.
    int dispatch(unsigned mask,Profile*,const SlotWork&);
};
// The caller generates regions in original command order. Its logical
// coordinates remain available to pack/reduce directly through local views.
struct LinearRegion { size_t a,b,c,abytes,bbytes,cbytes; };
struct LocalView { std::array<size_t,3> offset; };
struct LinearPartition {
    std::array<size_t,3> bytes{};
    std::vector<LocalView> views;
};
LinearPartition partition_linear(const std::vector<LinearRegion>&);

struct Relocation { Bo* bo; size_t offset, extent, word_index; };
struct Body {
    // Already validated engine body with Rocket terminal trailer. The three
    // bindings identify A, B, C in order; seal patches only their addresses.
    std::vector<uint64_t> words;
    std::array<Relocation,3> operands;
};
class Program {
    struct Segment {
        Bo* command=nullptr;
        Bo* output=nullptr;
        std::vector<Bo*> operands;
        std::vector<drm_rocket_task> tasks;
        std::vector<uint32_t> inputs;
        uint32_t writer=0;
        drm_rocket_job job{};
        drm_rocket_submit submit{};
    };
    Domain& domain_;
    Kind kind_;
    std::array<Segment,3> segments_{};
    int fresh_fence(unsigned,Segment&,Profile*,int&);
    int await(unsigned,int,uint64_t,Profile*,bool& retired);
    int submit(unsigned,uint64_t,Profile*);
    int retire(unsigned,uint64_t,Profile*);
    static void mark(Segment&,Bo::State);
public:
    Program(Domain&,Kind);
    Program(const Program&)=delete;
    Program& operator=(const Program&)=delete;
    void seal(unsigned slot,std::vector<Body>,Profile* setup=nullptr);
    int run(uint64_t absolute_deadline_ns,Profile*);
    int threaded_run(uint64_t,Profile*,const Domain::SlotWork& prepare,
                     const Domain::SlotWork& consume);
};
}
