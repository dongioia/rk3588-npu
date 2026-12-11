#include "rk_npu_half_bits.h"
// SPDX-License-Identifier: AGPL-3.0-or-later
// Included in the private V8-11 transport overlay. CPU-softmax QK/PV only.
thread_local bool gqa_scope = false;
thread_local bool gqa_quiet = false;
thread_local unsigned gqa_submit_count = 0, gqa_stage_count = 0;
thread_local bool n4g_fc_scope = false;
thread_local unsigned n4g_fc_stages = 0;
thread_local size_t n4g_k = 2560, n4g_n = 2560;

struct GqaProgram {
    std::vector<uint64_t> words;
    std::array<Host*, 3> buffers{};
    std::array<size_t, 3> slots{}, offsets{}, extents{};
};
using GqaSegment = std::vector<GqaProgram>;

std::vector<GqaSegment> bind_gqa(int fd, const rknpu_submit& req, bool fc) {
    const unsigned mask = req.core_mask;
    need((mask == 1 || mask == 3 || mask == 7) && req.flags == (RKNPU_JOB_PC|RKNPU_JOB_PINGPONG) &&
         req.timeout > 0 && req.timeout <= 5000, "GQA submit flags");
    const unsigned cores = __builtin_popcount(mask);
    if (fc) need(mask == 1 && req.iommu_domain_id == 11 && req.task_number == 1 &&
                 req.subcore_task[0].task_start == 0 && req.subcore_task[0].task_number == 1,
                 "N4G mb8 K2560 N2560 D11 single-task admission");
    auto& desc = by_handle(fd, req.task_obj_addr);
    need(desc.domain == req.iommu_domain_id && req.task_number > 0 && req.task_number <= 4095 &&
         req.task_number * sizeof(rknpu_task) <= desc.size, "GQA descriptor bounds");
    std::vector<rknpu_task> tasks(req.task_number);
    std::memcpy(tasks.data(), desc.ptr, tasks.size() * sizeof(rknpu_task));
    std::vector<GqaSegment> segments(cores);
    const unsigned slot = cores == 3 ? 2 : 0;
    size_t next = req.subcore_task[slot].task_start;
    for (unsigned c = 0; c < cores; ++c) {
        const auto range = req.subcore_task[slot + c];
        need(range.task_start == next && range.task_number && next < tasks.size() &&
             range.task_number <= tasks.size() - next, "GQA stage ranges");
        for (size_t i = next; i < next + range.task_number; ++i) {
            const auto& t = tasks[i];
            need(t.op_idx == 0 && t.enable_mask == 13 && t.regcmd_addr % 16 == 0 &&
                 t.regcfg_amount && t.regcfg_amount <= 256, "GQA QK/PV descriptor (LUT not admitted)");
            const size_t bytes = (size_t(t.regcfg_amount) + 4) * 8;
            auto& cmd = address(fd, req.iommu_domain_id, t.regcmd_addr, bytes);
            GqaProgram p;
            p.words.resize(bytes / 8);
            std::memcpy(p.words.data(), cmd.ptr + (t.regcmd_addr - cmd.addr), bytes);
            const bool link = i + 1 < next + range.task_number;
            auto* tail = p.words.data() + t.regcfg_amount;
            need(tail[0] == (link ? word(0x101, 0x10, uint32_t(tasks[i+1].regcmd_addr)) : word(1,0)) &&
                 tail[1] == word(0x101,0x14,link ? (tasks[i+1].regcfg_amount+1)/2+1 : 0) &&
                 tail[2] == word(0x41,0) && tail[3] == word(0x81,8,13), "GQA vendor link");
            const uint64_t tags[]{word(0x201,0x1070), word(0x201,0x1110), word(0x1001,0x4020)};
            const uint64_t geometry_tags[]{word(0x201,0x102c), word(0x201,0x1030), word(0x201,0x1034),
                word(0x1001,0x4024), word(0x1001,0x4030), word(0x1001,0x4034), word(0x1001,0x403c)};
            std::array<uint32_t,7> geometry{};
            std::array<bool,7> seen{};
            for (unsigned j = 0; j < t.regcfg_amount; ++j) {
                const auto tag = p.words[j] & tag_mask;
                for (size_t k = 0; k < geometry.size(); ++k) if (tag == geometry_tags[k]) {
                    need(!seen[k],"GQA duplicate geometry register");
                    seen[k] = true;
                    geometry[k] = uint32_t(p.words[j] >> 16);
                }
                // Only load addresses from the QK/PV ABI. Reject any nonzero DPU RDMA address.
                if (tag == word(0x2001,0x5018) || tag == word(0x2001,0x5038))
                    need(uint32_t(p.words[j] >> 16) == 0, "GQA unexpected RDMA address");
                for (size_t k = 0; k < 3; ++k) {
                    if (tag != tags[k]) continue;
                    const uint32_t addr = uint32_t(p.words[j] >> 16);
                    need(!p.buffers[k] && addr % 16 == 0, "GQA unique aligned operand");
                    auto& h = address(fd, req.iommu_domain_id, addr, 16);
                    need(&h != &cmd && &h != &desc, "GQA operand aliases metadata");
                    p.buffers[k] = &h;
                    p.slots[k] = j;
                    p.offsets[k] = addr - h.addr;
                }
            }
            need(p.buffers[0] && p.buffers[1] && p.buffers[2] && p.buffers[0] != p.buffers[1] &&
                 p.buffers[0] != p.buffers[2] && p.buffers[1] != p.buffers[2], "GQA operand binding");
            need(std::all_of(seen.begin(),seen.end(),[](bool x){return x;}),"GQA geometry registers");
            const size_t m = geometry[0], channel = (geometry[6] & 0xffff) + 1;
            const size_t pitch = geometry[2], weights = geometry[1];
            if (fc) {
                const auto has=[&](uint64_t w){return std::find(p.words.begin(),p.words.begin()+t.regcfg_amount,w)!=
                                                      p.words.begin()+t.regcfg_amount;};
                need(m == 8 && pitch == n4g_k*2 && channel == n4g_n &&
                     has(word(0x201,0x1020,(8u<<16)|1)) &&
                     has(word(0x201,0x1024,(uint32_t(n4g_k-1)<<16)|uint32_t(n4g_k))) &&
                     has(word(0x1001,0x4010,(2u<<29)|(2u<<26)|2)) &&
                     has(word(0x1001,0x4070,0x383)), "N4G plain FP16 program");
                need(p.offsets == std::array<size_t,3>{}, "N4G full operand views");
            }
            need(m && m <= 128 && pitch && pitch <= 8192 && pitch % 64 == 0 &&
                 channel <= 4096 && channel % 16 == 0 && geometry[6] >> 16 == channel-1 &&
                 weights == pitch * channel && geometry[3] == m * 16 &&
                 geometry[4] == m-1 && geometry[5] == 0,"GQA native FP16 layout");
            p.extents = {m*pitch,weights,m*channel*2};
            for (size_t k = 0; k < 3; ++k)
                need(p.extents[k] <= p.buffers[k]->size - p.offsets[k],"GQA full operand extent");
            tail[0] = 0;
            tail[1] = word(0x101,0x14);
            segments[c].push_back(std::move(p));
        }
        next += range.task_number;
    }
    return segments;
}

// opens, packed B allocations, B upload bytes, hits, B frees, closes,
// live B capacity, and peak B capacity. Fixture counters are logical only.
char n4i_mode = 'A';
std::array<uint64_t,8> n4i_stat{};
// Only the checked D11 single-task, resident-B path may retain scratch.
// A/C are mutable for one synchronous stage; packed commands are immutable
// across hits with the exact same translated program. All state belongs to
// the existing GqaDevice/DRM fd, not to the engine or a shared global pool.
bool n4o_frames = false;
constexpr size_t n4o_max_frames = 64;
constexpr uint64_t n4o_max_bytes = 16ULL << 20;
// successful stages, scratch creates, scratch reuses, cmd uploads,
// scratch frees, current frame bytes, peak frame bytes
std::array<uint64_t,7> n4o_stat{};
bool n4o_same_program(const std::vector<uint64_t>& saved, const std::vector<uint64_t>& incoming) {
    return !saved.empty() && saved == incoming;
}
struct GqaDevice {
    Context ctx;
    std::vector<r::MappedBo> owned;
    uint64_t fake_next = 0x100000;
    uint64_t allocated = 0;

    bool counted;
    std::map<uint32_t,r::MappedBo> resident;
    // Generations are monotonic within this fd, never derived from Host*.
    using FrameKey = std::array<uint64_t,4>; // B generation, A bytes, C bytes, reg words
    struct Frame {
        std::vector<r::MappedBo> bos; // C, A, command, in original allocation order
        r::Packed packed;
        std::vector<uint64_t> program;
        uint64_t bytes = 0;
    };
    std::map<FrameKey,Frame> frames;
    explicit GqaDevice(bool count=false) : counted(count) {
        ctx.domain = {0x475141,1};
        if (counted) ++n4i_stat[0];
        if (is_fixture) return;
        ctx.fd = r::open_rocket_node(device, r::Abi::rocket_1_1);
        if (ctx.fd < 0) native_stop("GQA open", ctx.fd);
        ctx.queue = std::make_unique<r::RocketSubmit>(ctx.fd,ctx.domain,r::Abi::rocket_1_1,r::linux_rocket_io(),nullptr);
        r::Caps caps{};
        ok(ctx.queue->caps(ctx.domain,&caps),"GQA caps");
        if (!caps.chain) native_stop("GQA chain disabled",-ESTALE);
    }
    void release(r::MappedBo& b) {
        if (is_fixture) return;
        const auto cap=b.bo.capacity;
        ok(ctx.queue->reject_release(b.bo.id),"GQA unregister");
        ok(r::destroy_idle_mapped_rocket_bo(ctx.fd,b),"GQA free");
        allocated -= cap;
    }
    void finish_stage() {
        for (auto& b : owned) release(b);
        owned.clear();
    }
    void drop_frame(Frame& f) {
        for (auto& b : f.bos) {
            release(b);
            ++n4o_stat[4];
        }
        n4o_stat[5] -= f.bytes;
    }
    ~GqaDevice() {
        finish_stage();
        for (auto& entry : frames) drop_frame(entry.second);
        for (auto& x : resident) {
            const auto cap=x.second.bo.capacity;
            release(x.second);
            n4i_stat[6] -= cap;
            ++n4i_stat[4];
        }
        if (!is_fixture) {
            ctx.queue.reset();
            if (::close(ctx.fd)) native_stop("GQA close",-errno);
        }
        if (counted) ++n4i_stat[5];
    }
    size_t allocate(size_t bytes) {
        need(bytes && bytes <= (1u << 27),"GQA BO bound");
        owned.reserve(owned.size() + 1);
        r::MappedBo b{};
        r::Id id{ctx.domain,++ctx.next,1};
        if (is_fixture) {
            const auto cap = (bytes + 4095) & ~size_t{4095};
            need(fake_next + cap < UINT32_MAX,"GQA fixture IOVA");
            b.bo = {id,cap,fake_next,uint32_t(ctx.next)};
            fake_next += cap;
        } else {
            ok(r::create_mapped_rocket_bo(ctx.fd,id,uint32_t(bytes),&b),"GQA allocate");
            ok(ctx.queue->add_mapped_bo(b.bo),"GQA register");
            allocated += b.bo.capacity;
            bo_peak = std::max(bo_peak,total_bo + allocated);
        }
        owned.push_back(b);
        return owned.size() - 1;
    }
    void transfer(size_t i, void* host, size_t bytes, bool upload) {
        auto& b = owned.at(i);
        need(bytes && bytes <= b.bo.capacity,"GQA transfer extent");
        if (is_fixture) return;
        const auto mode = upload ? r::Access::write : r::Access::read;
        ok(ctx.queue->begin(all(b),mode),"GQA begin sync");
        if (upload) std::memcpy(b.map.addr,host,bytes);
        else std::memcpy(host,b.map.addr,bytes);
        ok(ctx.queue->end(all(b),mode),"GQA end sync");
    }
    void execute(const r::Job& job, uint32_t output, uint64_t deadline) {
        if (is_fixture) return;
        cp::Row trace_row{};
        cp::JobTrace trace{};
        NativeInFlight guard([] { native_stop("GQA uncertain writer",-EIO); });
        need(cp::now() < deadline,"GQA submit deadline");
        cp::active = &trace_row;
        cp::current = &trace;
        guard.attempt();
        const auto began = gqa_quiet ? 0 : cp::now();
        r::JobId id{};
        ok(ctx.queue->submit(ctx.domain,job,&id),"GQA Rocket submit");
        if (cp::capture_writer(ctx.fd,output)) native_stop("GQA export writer",-EPROTO);
        ok(ctx.queue->wait(id,deadline),"GQA ppoll writer");
        const auto retired = gqa_quiet ? 0 : cp::now();
        guard.retired();
        cp::current = nullptr;
        cp::active = nullptr;
        need(trace.cpu_wait_start == 7 && trace.cpu_wait_return == 7,"GQA ppoll CPU7");
        ++gqa_submit_count;
        if (!gqa_quiet) std::fprintf(stderr,"GQA_JOB submit_ns=%llu retired_ns=%llu tasks=%zu cpu_start=%d cpu_end=%d\n",
                     static_cast<unsigned long long>(began),static_cast<unsigned long long>(retired),
                     job.tasks.size,trace.cpu_wait_start,trace.cpu_wait_return);
    }
};

// Included after GqaDevice. One D11 native context per live vendor owner.
// A packed Host allocation is the immutable generation; the handle is monotonic.
// The only admission mark is after successful FP16 packed-B creation and sync.
constexpr uint64_t n4i_cap = 256ULL << 20;
std::map<int, std::unique_ptr<GqaDevice>> n4i_devices;

bool n4i_resident() { return n4i_mode == 'B'; }

void n4i_select() {
    need(n4i_devices.empty(), "N4I previous native owner still live");
    n4i_stat = {};
    n4o_stat = {};
    const auto* frames = std::getenv("N4O_FP16_FRAME");
    need(!frames || !std::strcmp(frames,"0") || !std::strcmp(frames,"1"), "invalid N4O FP16 frame selector");
    n4o_frames = frames && frames[0]=='1';
    if (const auto* mode = std::getenv("N4I_FP16")) {
        need((mode[0] == 'A' || mode[0] == 'B') && !mode[1], "N4I invalid FP16 mode");
        n4i_mode = mode[0];
    } else n4i_mode = 'A';
    need(!n4o_frames || n4i_resident(), "N4O requires resident immutable B");
}

int n4i_seal(int fd, const rk_npu_mem& mem, unsigned k, unsigned n, unsigned layout) {
    const auto* mode = std::getenv("N4I_FP16");
    if (!mode || std::strcmp(mode, "B")) return RK_NPU_OK;
    try {
        auto& h = by_handle(fd, mem.handle);
        need(h.domain == 11 && h.ptr == mem.vaddr && h.addr == mem.dma_addr &&
             !h.layout && layout == 1 && uint64_t(k)*n*2 == h.size,
             "N4I packed-B seal mismatch");
        if (::mprotect(h.ptr,h.size,PROT_READ)) return RK_NPU_ERR_IOCTL;
        h.layout = layout; h.k = k; h.n = n;
        return RK_NPU_OK;
    } catch (const std::exception&) { return RK_NPU_ERR_PARAM; }
}

GqaDevice& n4i_device(int fd) {
    need(clients.count(fd), "N4I missing host context owner");
    auto it = n4i_devices.find(fd);
    if (it == n4i_devices.end()) it = n4i_devices.emplace(fd, std::make_unique<GqaDevice>(true)).first;
    return *it->second;
}

const r::MappedBo& n4i_weight(GqaDevice& dev, const GqaProgram& p) {
    const auto& h = *p.buffers[1];
    need(h.domain == 11 && h.layout == 1 && h.k == n4g_k && h.n == n4g_n &&
         !p.offsets[1] && p.extents[1] == h.size, "N4I unsealed or incompatible packed FP16 weight");
    auto it = dev.resident.find(h.handle);
    if (it != dev.resident.end()) {
        ++n4i_stat[3];
        return it->second;
    }
    need(h.size <= n4i_cap - n4i_stat[6], "N4I resident B memory budget");
    auto& saved = dev.resident.try_emplace(h.handle).first->second;
    try {
        const auto i = dev.allocate(h.size);
        dev.transfer(i,h.ptr,h.size,true);
        saved = dev.owned.back();
        dev.owned.pop_back(); // now owned by this host generation, not the stage
    } catch (...) {
        dev.resident.erase(h.handle);
        throw;
    }
    ++n4i_stat[1]; n4i_stat[2] += h.size;
    n4i_stat[6] += saved.bo.capacity;
    n4i_stat[7] = std::max(n4i_stat[7],n4i_stat[6]);
    return saved;
}

void n4i_host_drop(int fd, uint32_t handle) {
    const auto dev = n4i_devices.find(fd);
    if (dev == n4i_devices.end()) return;
    auto& d = *dev->second;
    const auto w = d.resident.find(handle);
    if (w == d.resident.end()) return;
    for (auto it=d.frames.begin(); it!=d.frames.end(); ) {
        if (it->first[0] != handle) { ++it; continue; }
        d.drop_frame(it->second);
        it=d.frames.erase(it);
    }
    const auto cap = w->second.bo.capacity;
    d.release(w->second); // reject_release checks pending access/ownership
    n4i_stat[6] -= cap;
    ++n4i_stat[4];
    d.resident.erase(w);
}

void n4i_host_close(int fd) {
    const auto it = n4i_devices.find(fd);
    if (it == n4i_devices.end()) return;
    need(it->second->resident.empty(), "N4I native context outlived packed owner destruction");
    n4i_devices.erase(it);
}

int submit_gqa(int fd, const rknpu_submit& req, uint64_t now, bool fc = false) {
    need(now < useful_deadline,"GQA useful deadline");
    auto segments = bind_gqa(fd,req,fc);
    const uint64_t cutoff = std::min(useful_deadline, now + uint64_t(req.timeout)*1000000);
    Host* writer = segments.front().front().buffers[2];
    std::vector<std::pair<size_t,size_t>> writes;
    for (const auto& segment : segments) for (const auto& p : segment) {
        need(p.buffers[2] == writer && p.buffers[0] != writer && p.buffers[1] != writer,"GQA one writer per stage");
        writes.emplace_back(p.offsets[2],p.offsets[2]+p.extents[2]);
    }
    std::sort(writes.begin(),writes.end());
    for (size_t i = 1; i < writes.size(); ++i)
        need(writes[i-1].second <= writes[i].first,"GQA stage output ranges overlap");
    need(cp::now() < cutoff,"GQA stage deadline before BO allocation");
    const bool retain = fc && n4i_resident();
    std::optional<GqaDevice> transient;
    if (!retain) transient.emplace(fc);
    auto& dev = retain ? n4i_device(fd) : *transient;
    using Frames = decltype(dev.frames);
    struct Stage {
        GqaDevice* retained;
        uint64_t temp_b=0;
        Frames::iterator entry{};
        bool cached=false, complete=false;
        ~Stage(){
            if (cached && complete) {
                entry->second.bos.swap(retained->owned);
            } else if (retained) {
                const auto n=retained->owned.size();
                retained->finish_stage();
                if (cached) {
                    n4o_stat[4] += n;
                    retained->drop_frame(entry->second);
                    retained->frames.erase(entry);
                }
            }
            if (temp_b) { n4i_stat[6] -= temp_b; ++n4i_stat[4]; }
        }
    } stage{retain ? &dev : nullptr};
    GqaDevice::Frame* frame=nullptr;
    bool reuse=false;
    const bool counted=retain && !is_fixture;
    if (counted && n4o_frames) {
        need(segments.size()==1 && segments[0].size()==1 && dev.owned.empty(), "N4O synchronous one-stage ownership");
        const auto& p=segments[0][0];
        const GqaDevice::FrameKey key={p.buffers[1]->handle,p.buffers[0]->size,writer->size,p.words.size()};
        auto it=dev.frames.find(key);
        reuse=it!=dev.frames.end();
        if (!reuse) {
            need(dev.frames.size()<n4o_max_frames, "N4O frame count budget");
            it=dev.frames.try_emplace(key).first;
        }
        frame=&it->second;
        need(frame->bos.size()==(reuse?3u:0u), "N4O frame ready state");
        stage.entry=it;
        stage.cached=true;
        frame->bos.swap(dev.owned);
    }
    std::map<Host*,size_t> buffers;
    auto buffer = [&](Host* h) {
        const auto it = buffers.find(h);
        if (it != buffers.end()) return it->second;
        const auto id = reuse ? buffers.size() : dev.allocate(h->size);
        if (reuse) need(id<2 && (id==0)==(h==writer), "N4O scratch view identity");
        if (counted) ++n4o_stat[reuse?2:1];
        // Preserve the bytes outside this stage's written head ranges.
        dev.transfer(id,h->ptr,h->size,true);
        buffers.emplace(h,id);
        return id;
    };
    const size_t out = buffer(writer);
    unsigned tasks = 0;
    for (auto& segment : segments) {
        std::vector<r::View> inputs;
        std::vector<r::ArrayRef<uint64_t>> programs;
        size_t command_bytes = 0;
        for (auto& p : segment) {
            for (size_t k = 0; k < 3; ++k) {
                const auto before = buffers.size();
                const auto& b = (retain && k==1) ? n4i_weight(dev,p).bo : dev.owned.at(buffer(p.buffers[k])).bo;
                if (fc && !retain && k==1 && buffers.size()!=before) {
                    ++n4i_stat[1]; n4i_stat[2] += p.buffers[k]->size;
                    stage.temp_b = b.capacity;
                    n4i_stat[6] += b.capacity;
                    n4i_stat[7] = std::max(n4i_stat[7],n4i_stat[6]);
                }
                uint32_t address32 = 0;
                need(r::resolve_view(b,{b.id,p.offsets[k],p.extents[k]},&address32)==r::Status::ok,"GQA Rocket relocation");
                auto& w = p.words[p.slots[k]];
                w = (w & tag_mask) | (uint64_t(address32) << 16);
                if (k < 2 && std::none_of(inputs.begin(),inputs.end(),[&](auto v){return v.base.allocation == b.id.allocation;}))
                    inputs.push_back({b.id,0,b.capacity});
            }
            programs.push_back({p.words.data(),p.words.size()});
            command_bytes += ((p.words.size()+1)&~size_t{1}) * 8;
        }
        const auto cmd = reuse ? size_t{2} : dev.allocate(command_bytes);
        const auto& commands = dev.owned[cmd];
        const auto& output = dev.owned[out];
        const bool chain = programs.size() > 1;
        if (counted) ++n4o_stat[reuse?2:1];
        if (frame) need(!chain && dev.owned.size()==3 && command_bytes<=commands.bo.capacity,
                        "N4O frame command extent/shape");
        r::Packed transient_command;
        auto& packed = frame ? frame->packed : transient_command;
        if (!frame || !n4o_same_program(frame->program,segment[0].words)) {
            need(r::pack_job(commands.bo,all(commands),chain,{programs.data(),programs.size()},&packed)==r::Status::ok,
                 "GQA pack Rocket job");
            dev.transfer(cmd,packed.words.data(),packed.words.size()*8,true);
            if (counted) ++n4o_stat[3];
            if (frame) frame->program=segment[0].words;
        }
        const r::View result = all(output);
        r::Job job{all(commands),{packed.tasks.data(),packed.tasks.size()},{inputs.data(),inputs.size()},{&result,1},chain};
        // Single fd and explicit fence between segments: preserve shared output ownership.
        dev.execute(job,output.bo.native_handle,cutoff);
        tasks += packed.tasks.size();
    }
    dev.transfer(out,writer->ptr,writer->size,false);
    if (frame && !reuse) {
        uint64_t bytes=0;
        for (const auto& bo : dev.owned) bytes+=bo.bo.capacity;
        need(bytes<=n4o_max_bytes-n4o_stat[5], "N4O frame byte budget");
        frame->bytes=bytes;
        n4o_stat[5]+=bytes;
        n4o_stat[6]=std::max(n4o_stat[6],n4o_stat[5]);
    }
    stage.complete=true;
    if (counted) {
        ++n4o_stat[0];
        if (!frame) n4o_stat[4]+=dev.owned.size();
    }

    // Device-free reference: evaluate the checked legacy vendor operand views.
    // Do not use the candidate's local BO resolver or S02 graph.
    if (is_fixture) {
        using namespace rknpu2_matmul_open::bits;
        size_t nonzero = 0, fp16_outputs = 0;
        std::map<std::pair<size_t,size_t>,unsigned> shapes;
        for (const auto& segment : segments) for (const auto& p : segment) {
            const auto reg_value = [&](uint64_t tag) {
                const auto it=std::find_if(p.words.begin(),p.words.end(),[&](auto w){return (w & tag_mask)==tag;});
                need(it!=p.words.end(),"adapter fixture register");
                return size_t(uint32_t(*it>>16));
            };
            const size_t m=reg_value(word(0x201,0x102c)),k=reg_value(word(0x201,0x1034))/2;
            const size_t n=(reg_value(word(0x1001,0x403c)) & 0xffff)+1;
            need(p.extents==std::array<size_t,3>{m*k*2,k*n*2,m*n*2},"adapter FP16 fixture extents");
            const auto a=reinterpret_cast<const uint16_t*>(p.buffers[0]->ptr+p.offsets[0]);
            const auto b=reinterpret_cast<const uint16_t*>(p.buffers[1]->ptr+p.offsets[1]);
            auto c=reinterpret_cast<uint16_t*>(p.buffers[2]->ptr+p.offsets[2]);
            std::vector<double> dense_a, column;
            if (fc) {
                dense_a.resize(m*k); column.resize(k);
                for (size_t r=0;r<m;++r) for(size_t x=0;x<k;++x)
                    dense_a[r*k+x]=half_to_float(a[(x/8*m+r)*8+x%8]);
            }
            for (size_t j=0;j<n;++j) {
                if (fc) for(size_t x=0;x<k;++x)
                    column[x]=half_to_float(b[(j/16)*16*k+(x/32)*512+(j%16)*32+x%32]);
                for (size_t r=0;r<m;++r) {
                double acc=0;
                if (fc) {
                    for(size_t x=0;x<k;++x) acc+=dense_a[r*k+x]*column[x];
                } else for(size_t x=0;x<k;++x){
                    const auto ai=(x/8*m+r)*8+x%8;
                    const auto bi=(j/16)*16*k+(x/32)*512+(j%16)*32+x%32;
                    acc+=double(half_to_float(a[ai]))*double(half_to_float(b[bi]));
                }
                const auto h=float_to_half(float(acc));
                c[(j/8*m+r)*8+j%8]=h;
                nonzero+=bool(h&0x7fff);
                ++fp16_outputs;
                }
            }
            ++shapes[{k,n}];
        }
        std::fprintf(stderr,"ADAPTER_FP16_FIXTURE stage=%u fp16_outputs=%zu nonzero=%zu",
                     gqa_stage_count,fp16_outputs,nonzero);
        for(const auto& item:shapes)
            std::fprintf(stderr," %zux%zu:%u",item.first.first,item.first.second,item.second);
        std::fputc('\n',stderr);
    }
    ++gqa_stage_count;
    if (fc) ++n4g_fc_stages;
    if (!gqa_quiet) std::fprintf(stderr,is_fixture?"GQA_FIXTURE_SUBMIT segments=%zu tasks=%u\n":"GQA_DEVICE_SUBMIT segments=%zu tasks=%u\n",
                 segments.size(),tasks);
    return RK_NPU_OK;
}
