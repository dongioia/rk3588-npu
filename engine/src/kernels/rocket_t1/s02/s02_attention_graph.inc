// SPDX-License-Identifier: AGPL-3.0-or-later
// Included beside the original FP16 graph builder and arithmetic.
namespace {
using namespace rocket_t1;
void attention_require(bool ok){if(!ok)throw Error{RK_NPU_ERR_PARAM};}
uint32_t attention_bytes(size_t n){attention_require(n && n<=UINT32_MAX-4095);return uint32_t(n);}
struct NativeAttentionTask {
    std::vector<uint64_t> body;
    std::array<size_t,3> addr{};
    std::array<size_t,3> offset{},extent{};
};
std::vector<NativeAttentionTask> attention_tasks(rk_npu_iommu_domain* domain,const rk_npu_attention_f16_config& cfg,
    int batch,int m,int n,int k,int n_tile=0){
    // The existing emitter needs sizes and a coordinate origin, not backing
    // storage. These descriptors never reach the vendor allocation/submit API.
    Buffer a,b,c;
    for(auto* x:{&a,&b,&c}){
        x->mem.ctx_id=domain->ctx->id;x->mem.iommu_domain_id=domain->id;
        x->mem.size=UINT32_MAX;
    }
    Matmul mm;
    auto tasks=mm.build(domain,cfg,batch,m,n,k,a,b,c,n_tile);
    std::vector<NativeAttentionTask> result;
    for(auto& task:tasks){
        attention_require(task.op_idx==0 && task.enable_mask==13 && task.body.size()<=256);
        const auto get=[&](uint16_t tag,uint16_t addr){
            const auto i=index(task,tag,addr);
            attention_require(std::count_if(task.body.begin(),task.body.end(),[&](uint64_t w){return reg(w,tag,addr);})==1);
            return value(task.body[i]);
        };
        const size_t rows=get(T_CNA,0x102c),pitch=get(T_CNA,0x1034),weights=get(T_CNA,0x1030);
        const auto channels=get(T_DPU,0x403c);
        const size_t cols=(channels&0xffff)+1;
        attention_require(rows==size_t(m) && pitch==size_t(k)*2 && cols==size_t(align_up(n,32)) &&
            (channels>>16)==cols-1 && weights==pitch*cols && get(T_DPU,0x4024)==rows*16 &&
            get(T_DPU,0x4030)==rows-1 && get(T_DPU,0x4034)==0);
        for(const auto word:task.body)if(reg(word,T_RDMA,0x5018) || reg(word,T_RDMA,0x5038))attention_require(!value(word));
        NativeAttentionTask out;
        out.addr={index(task,T_CNA,0x1070),index(task,T_CNA,0x1110),index(task,T_DPU,0x4020)};
        for(unsigned j=0;j<3;++j)out.offset[j]=value(task.body[out.addr[j]]);
        out.extent={rows*pitch,weights,rows*cols*2};
        out.body=std::move(task.body);
        out.body.insert(out.body.end(),{0,E(T_PC_REG,R_PC_REGISTER_AMOUNTS,0),E(T_VERSION,0,0),E(T_PC,R_OPERATION_ENABLE,13)});
        result.push_back(std::move(out));
    }
    attention_require(result.size()==size_t(batch));
    return result;
}
void emit_attention_profile(const CallRecord& record){record.emit(stderr);}
}

void Graph::prepare_direct(Cache& cache){
    auto& owner=*cache.direct;
    const auto& layout=owner.kv->layout();
    const size_t qs=size_t(m)*shape.key_dim*2,ss=size_t(m)*span*2,ps=size_t(m)*(shape.value_dim+32)*2;
    const auto mask=(1u<<layout.slots)-1;
    auto next=std::make_unique<Direct>();
    owner.runtime.invoke(*owner.io,{next_identity(),next->id,mask,Kind::qk,CallPhase::setup},[&](CallProbe& p){
        const auto qt=attention_tasks(domain,cfg,1,m,span,shape.key_dim,std::min(span,QK_CHANNEL_TILE));
        const auto& qk=qt.front();
        attention_require((qk.offset==std::array<size_t,3>{0,0,0}) && qk.extent[0]==qs && qk.extent[2]==ss);
        Bodies queries,values;
        for(unsigned s=0;s<layout.slots;++s){
            const auto& local=layout.slot(s);
            next->q[s]=&owner.domain.create(s,attention_bytes(qs*local.heads));
            next->score[s]=&owner.domain.create(s,attention_bytes(ss*local.heads));
            next->partial[s]=&owner.domain.create(s,attention_bytes(ps*blocks*local.heads));
            for(int i=0;i<local.heads;++i){
                const int h=local.first+i;
                next->local_head[h]=i;next->slot[h]=s;
                auto key=owner.kv->key(h,0,span,qk.addr[1]);
                attention_require(key.extent==qk.extent[1]);
                queries[s].push_back({qk.body,{{{next->q[s],qs*i,qs,qk.addr[0]},key,
                    {next->score[s],ss*i,ss,qk.addr[2]}}}});
            }
        }
        auto pv=[&](int count,int width,bool tail){
            const auto bodies=attention_tasks(domain,cfg,count,m,shape.value_dim+1,width);
            for(unsigned s=0;s<layout.slots;++s){
                const auto& local=layout.slot(s);
                for(int i=0;i<local.heads;++i)for(int j=0;j<count;++j){
                    const auto& b=bodies[j];
                    const size_t aa=size_t(m)*width*2;
                    const int block=tail?blocks-1:j;
                    attention_require(b.offset[0]==size_t(j)*aa && b.offset[1]==size_t(j)*(shape.value_dim+32)*width*2 &&
                        b.offset[2]==size_t(j)*ps && b.extent[0]==aa && b.extent[2]==ps);
                    const auto v=owner.kv->value(local.first+i,block,width,b.addr[1]);
                    attention_require(v.extent==b.extent[1]);
                    values[s].push_back({b.body,{{{next->score[s],ss*i+size_t(m)*block*cfg.kv_tile*2,aa,b.addr[0]},v,
                        {next->partial[s],ps*(i*blocks+block),ps,b.addr[2]}}}});
                }
            }
        };
        if(full)pv(full,cfg.kv_tile,false);
        if(tail_length)pv(1,tail_length,true);
        next->stages=std::make_unique<AttentionStages>(owner.domain,std::move(queries),std::move(values),p.transport(),p.transport());
        return 0;
    },emit_attention_profile);
    direct=std::move(next);bound=&cache;
}

void Graph::run_direct(Cache& cache,const uint16_t* query,int start,float* output,uint64_t deadline){
    auto& owner=*cache.direct;
    auto& g=*direct;
    const auto& layout=owner.kv->layout();
    const auto mask=(1u<<layout.slots)-1;
    const auto phase=g.uses==0?CallPhase::first_use:g.uses<3?CallPhase::warmup:CallPhase::resident;
    const auto call=next_identity();
    struct Invocation { Graph& g; CallProbe& probe; int start,length; float* out; };
    std::copy_n(cache.value_absmax,cache.h(),value_absmax);
    const int qk=owner.runtime.invoke(*owner.io,{call,g.id,mask,Kind::qk,phase},[&](CallProbe& p){
        const size_t width=size_t(m)*shape.key_dim;
        const auto pack=[&](unsigned s,Profile* local_profile){
            const auto& local=layout.slot(s);
            const size_t bytes=width*local.heads*2;
            auto& qbuf=*g.q[s];
            const int rc=owner.domain.begin(qbuf,Access::write,bytes,local_profile);
            if(rc)return rc;
            auto* base=static_cast<uint16_t*>(qbuf.data());
            time_slot(*owner.io,local_profile,&Profile::pack_ns,[&]{
                for(int i=0;i<local.heads;++i)pack_q_head(query,base+width*i,local.first+i,1,0);
            });
            return owner.domain.end(qbuf,bytes,local_profile);
        };
        if(owner.domain.threaded())return g.stages->run_qk_threaded(deadline,p.transport(),pack,
            [&](unsigned s,Profile* local_profile){
                const auto& heads=layout.slot(s);
                const auto& views=g.stages->scores(s);
                for(int i=0;i<heads.heads;++i)
                    g.score_view[heads.first+i]=reinterpret_cast<uint16_t*>(views[i].data);
                struct Clear{uint16_t** first;int count;~Clear(){std::fill_n(first,count,nullptr);}}
                    clear{g.score_view.data()+heads.first,heads.heads};
                time_slot(*owner.io,local_profile,&Profile::reduce_ns,[&]{
                    stable_softmax_range(start,nullptr,cache.length,heads.first,heads.first+heads.heads,int(s));
                });
                return 0;
            });
        for(unsigned s=0;s<layout.slots;++s){
            if(int rc=pack(s,p.transport()))return rc;
        }
        Invocation args{*this,p,start,cache.length,output};
        return g.stages->run_qk(deadline,[](void* raw,const SegmentViews<std::byte>& views){
            auto& x=*static_cast<Invocation*>(raw);auto& graph=x.g;
            auto& direct=*graph.direct;
            for(int h=0;h<graph.cfg.kv_heads;++h)
                direct.score_view[h]=reinterpret_cast<uint16_t*>(views[direct.slot[h]][direct.local_head[h]].data);
            struct Clear{Direct& d;~Clear(){d.score_view.fill(nullptr);}} clear{direct};
            x.probe.time(CpuPhase::reduce,[&]{graph.stable_softmax(x.start,nullptr,x.length);});
            return 0;
        },&args,p.transport());
    },emit_attention_profile);
    if(qk)throw Error{RK_NPU_ERR_SUBMIT};
    const int pv=owner.runtime.invoke(*owner.io,{call,g.id,mask,Kind::pv,phase},[&](CallProbe& p){
        if(owner.domain.threaded())return g.stages->run_pv_threaded(p.transport(),
            [&](unsigned s,Profile* local_profile){
                const auto& heads=layout.slot(s);
                const auto& views=g.stages->partials(s);
                for(int i=0;i<heads.heads;++i)
                    g.partial_view[heads.first+i]=reinterpret_cast<const uint16_t*>(views[i*(full?full:1)].data);
                struct Clear{const uint16_t** first;int count;~Clear(){std::fill_n(first,count,nullptr);}}
                    clear{g.partial_view.data()+heads.first,heads.heads};
                time_slot(*owner.io,local_profile,&Profile::reduce_ns,[&]{
                    finish_range(output,0,0,false,heads.first,heads.first+heads.heads,true);
                });
                return 0;
            });
        Invocation args{*this,p,start,cache.length,output};
        return g.stages->run_pv([](void* raw,const SegmentViews<const std::byte>& views){
            auto& x=*static_cast<Invocation*>(raw);auto& graph=x.g;
            auto& direct=*graph.direct;
            for(int h=0;h<graph.cfg.kv_heads;++h){
                const int i=direct.local_head[h];
                const auto s=direct.slot[h];
                direct.partial_view[h]=reinterpret_cast<const uint16_t*>(views[s][i*(graph.full?graph.full:1)].data);
            }
            struct Clear{Direct& d;~Clear(){d.partial_view.fill(nullptr);}} clear{direct};
            x.probe.time(CpuPhase::reduce,[&]{graph.finish(x.out);});
            return 0;
        },&args,p.transport());
    },emit_attention_profile);
    if(pv)throw Error{RK_NPU_ERR_SUBMIT};
    ++g.uses;
    if(owner.fixture && g.uses==1)std::fprintf(stderr,"S02_T1_KV prefix=%d visible=%d cache=%llu span=%d full=%d tail=%d slots=%u source=fixture-fp16-command-views\n",
        start,cache.length,static_cast<unsigned long long>(cache.identity),span,full,tail_length,layout.slots);
}

static void run_direct_gqa(Workspace& w,Cache& c,const uint16_t* q,int start,float* out){
    compatible(w,c);
    if(w.poisoned || c.poisoned)throw Error{RK_NPU_ERR_SUBMIT};
    attention_require(w.cfg.flags==c.cfg.flags && w.cfg.mask_mode==c.cfg.mask_mode &&
        core_mask(w.cfg)==core_mask(c.cfg) && w.cfg.timeout_ms==c.cfg.timeout_ms &&
        c.length>0 && start==c.length-1);
    const auto deadline=s02::attention_deadline(c.direct->fixture,w.cfg.timeout_ms?w.cfg.timeout_ms:2000);
    if(!deadline)throw Error{RK_NPU_ERR_SUBMIT};
    const int span=align_up(c.length,32);
    auto& graphs=c.direct->graphs;
    try{
        auto it=graphs.find(span);
        if(it==graphs.end()){
            auto cfg=w.cfg;cfg.mask_mode=RK_NPU_ATTENTION_F16_NO_MASK;
            auto graph=std::make_shared<Graph>(w.lease.domain,cfg,1,span,c,w.shape);
            it=graphs.emplace(span,std::move(graph)).first;
        }
        it->second->run_direct(c,q,start,out,deadline);
    }catch(...){w.poisoned=c.poisoned=true;throw;}
}
