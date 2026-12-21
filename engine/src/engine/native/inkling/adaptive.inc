#include "down.inc"
// SPDX-License-Identifier: AGPL-3.0-only
// One cache per model mapping. Admission rationale and prior art in ADAPTIVE.md.
#ifdef INKLING_TOKEN
#include "token.inc"
#endif
struct Adaptive {
#ifdef INKLING_TOKEN
    TokenGate one;
#endif
    static constexpr int E=128, N=128, G=72, panels=H/4;
    struct Panel {
        int8_t code[G][8][16];
        float sub[G][4], scale[9][4];
    };
    static constexpr size_t bytes=sizeof(Panel)*panels;
    static_assert(bytes==6054912);
    struct Slot {
        std::unique_ptr<Panel[]> data;
        int key=-1;
        uint64_t pinned=0;
    };
    struct Work {
        int id, count;
        float scale;
        Panel *packed;
        bool hit;
        int row[N];
    };
    struct Stats {
        uint64_t visits=0, hits=0, loads=0, evictions=0, transient=0, arm_rows=0, ggml_rows=0;
    } stats;
    std::vector<Slot> slots;
    unsigned demand[24*E]{};
    uint64_t tick=0;
    int32_t lut[256][16];
    block_q8_K input[N][9];
    Work work[E];
    // Runtime defaults. Qualification tools can restore the four-core control.
    Down down;
    bool use_down=true;
    bool wide_decode=true;
    int threshold=4;
    int rows=N;
    int jobs=0, layer=0;
    T w=nullptr, scales=nullptr;
    std::atomic<int> cursor{0};
    explicit Adaptive(size_t limit):slots(limit/bytes){
        for(int i=0;i<256;i++)for(int s=0;s<16;s++){
            int8_t q[4];
            for(int k=0;k<4;k++){
                int v=(iq3xxs_grid[i]>>(8*k))&255;
                q[k]=(s&(1<<k))?-v:v;
            }
            memcpy(&lut[i][s],q,4);
        }
    }
    void pack(Panel &p,int expert,int j)const{
        auto base=static_cast<const char*>(w->data)+expert*w->nb[2];
        for(int l=0;l<4;l++){
            auto blocks=reinterpret_cast<const block_iq3_xxs*>(base+(j+l)*w->nb[1]);
            for(int b=0;b<9;b++){
                auto &q=blocks[b];
                p.scale[b][l]=ggml_fp16_to_fp32(q.d);
                for(int u=0;u<8;u++){
                    int g=b*8+u;
                    uint32_t meta;
                    memcpy(&meta,q.qs+64+4*u,4);
                    p.sub[g][l]=0.5f+float(meta>>28);
                    for(int t=0;t<4;t++){
                        auto signs=ksigns_iq2xs[(meta>>(7*t))&127];
                        auto idx=q.qs+8*u+2*t;
                        memcpy(p.code[g][2*t]+4*l,&lut[idx[0]][signs&15],4);
                        memcpy(p.code[g][2*t+1]+4*l,&lut[idx[1]][signs>>4],4);
                    }
                }
            }
        }
    }
    // Only the routing worker mutates the directory. Lock all hits for this
    // visit before selecting victims. A rejected candidate can use stack tiles.
    // Each IQ3 tensor is addressed by physical layer and expert. The default
    // threshold is one four-row tile for both misses and hits.
    // Replace a resident only for a demand score over 25% higher.
    void route(int32_t *ids,const float *x){
        jobs=0;
        cursor.store(0,std::memory_order_relaxed);
        ++stats.visits;
        if(++tick%32==0)for(auto &d:demand)d/=2;
        int count[E]{},rank[E];
        // One reverse scan constructs stable per-expert lists. Index zero is
        // the end marker and the stored indices are one-based.
        int head[E]{},next[8*N];
        stats.ggml_rows+=8*rows;
        Slot *hit[E]{};
        for(int i=8*rows-1;i>=0;--i){
            if(ids[i]<0 || ids[i]>=E)return;
            ++count[ids[i]];
            next[i]=head[ids[i]];
            head[ids[i]]=i+1;
        }
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        if(!quant)return;
        bool repeat[E]{};
        for(int e=0;e<E;e++){
            rank[e]=e;
            if(count[e]>rows)return;
            repeat[e]=demand[layer*E+e]!=0;
            demand[layer*E+e]+=count[e];
        }
        for(auto &s:slots)if(s.key>=0 && s.key/E==layer && count[s.key%E]>=4){
            s.pinned=tick;
            hit[s.key%E]=&s;
        }
        auto score=[&](int e){return demand[layer*E+e];};
        std::sort(rank,rank+E,[&](int a,int b){
            return score(a)!=score(b)?score(a)>score(b):a<b;
        });
        bool encoded[N]{};
        for(int e:rank){
            Slot *s=hit[e];
            bool resident=s!=nullptr;
            if(count[e]<(resident?4:threshold))continue;
            if(!resident && repeat[e] && score(e)>=32){
                for(auto &v:slots){
                    if(v.pinned==tick)continue;
                    if(v.key<0){s=&v;break;}
                    if(demand[v.key]*5<score(e)*4 && (!s || demand[v.key]<demand[s->key]))s=&v;
                }
                if(s){
                    if(!s->data)s->data.reset(new(std::nothrow) Panel[panels]);
                    if(!s->data)s=nullptr;
                }
                if(s){
                    stats.evictions+=s->key>=0;
                    s->key=layer*E+e;
                    s->pinned=tick;
                    ++stats.loads;
                }
            }
            stats.hits+=resident;
            stats.transient+=!s;
            auto &job=work[jobs++];
            job.id=e;
            job.count=0;
            job.hit=resident;
            job.packed=s?s->data.get():nullptr;
            job.scale=scales?static_cast<float*>(scales->data)[e]:1.f;
            for(int i=head[e]-1;i>=0;i=next[i]-1){
                int token=i/8;
                if(!encoded[token]){
                    quant(x+token*H,input[token],H);
                    encoded[token]=true;
                }
                job.row[job.count++]=i;
                ids[i]=-1;
            }
            stats.arm_rows+=job.count;
            stats.ggml_rows-=job.count;
        }
    }
#ifdef INKLING_PLACE
#include "schedule.inc"
#endif
#ifdef INKLING_GRAPH8
    const float *routed[E]{};
    void select8(const float *x);
#endif
    void compute(const Work &job,int j,float *out)const{
#ifdef INKLING_GRAPH8
        if(auto src=routed[job.id]){
            if(job.packed && !job.hit)pack(job.packed[j/4],job.id,j);
            for(int i=0;i<job.count;i++)
                memcpy(out+job.row[i]*H+j,src+i*H+j,4*sizeof(float));
            return;
        }
#endif
#ifdef INKLING_PLACE
        if(placement && placement->selected>=0 && &job==work+placement->selected && j<Placement::cols){
            // A GPU hit can coincide with a fresh CPU slot. Complete that slot
            // before a later request reads it with placement disabled.
            if(job.packed && !job.hit)pack(job.packed[j/4],job.id,j);
            return;
        }
#endif
        Panel local;
        Panel &p=job.packed?job.packed[j/4]:local;
        if(!job.hit)pack(p,job.id,j);
#ifdef INKLING_PLACE
        if(placement && placement->stage>=0 && &job==work+placement->stage && j<Placement::cols)
            placement->store(p,j);
#endif
        for(int i=0;i<job.count;i+=4){
            float32x4_t sum[4]{};
            const block_q8_K *a[4];
            for(int r=0;r<4;r++)a[r]=input[job.row[std::min(i+r,job.count-1)]/8];
            for(int b=0;b<9;b++){
                float32x4_t pair[4][2]{};
                for(int u=0;u<8;u++){
                    int g=8*b+u;
                    int32x4_t dot[4]{};
                    for(int k=0;k<8;k+=4){
                        auto y=vld1q_s8_x4(p.code[g][k]);
                        for(int r=0;r<4;r++){
                            auto v=vld1q_s8(a[r][b].qs+u*32+k*4);
                            auto z=vdotq_laneq_s32(dot[r],y.val[0],v,0);
                            z=vdotq_laneq_s32(z,y.val[1],v,1);
                            z=vdotq_laneq_s32(z,y.val[2],v,2);
                            dot[r]=vdotq_laneq_s32(z,y.val[3],v,3);
                        }
                    }
                    auto sub=vld1q_f32(p.sub[g]);
                    for(int r=0;r<4;r++){
                        auto &part=pair[r][u%2];
                        part=vfmaq_f32(part,vcvtq_f32_s32(dot[r]),sub);
                    }
                }
                for(int r=0;r<4;r++){
                    auto factor=vmulq_n_f32(vld1q_f32(p.scale[b]),a[r][b].d);
                    sum[r]=vfmaq_f32(sum[r],vaddq_f32(pair[r][0],pair[r][1]),factor);
                }
            }
            for(int r=0;r<4 && i+r<job.count;r++)
                vst1q_f32(out+job.row[i+r]*H+j,vmulq_n_f32(vmulq_n_f32(sum[r],0.5f),job.scale));
        }
    }
    static void mask(T dst,const ggml_tensor *ids,const ggml_tensor *x,int ith,int,void *ctx){
        if(ith)return;
        memcpy(dst->data,ids->data,ggml_nbytes(ids));
        auto &a=*static_cast<Adaptive*>(ctx);
        a.route(static_cast<int32_t*>(dst->data),static_cast<const float*>(x->data));
#ifdef INKLING_PLACE
        if(a.placement)a.placement->choose(a);
#endif
#ifdef INKLING_GRAPH8
        a.select8(static_cast<const float*>(x->data));
#endif
    }
    static void fill(T dst,const ggml_tensor *,const ggml_tensor *,int ith,int,void *ctx){
        (void)ith;
        auto &a=*static_cast<Adaptive*>(ctx);
        for(;;){
            int p=a.cursor.fetch_add(8,std::memory_order_relaxed);
            if(p>=a.jobs*panels)break;
            for(int k=0;k<8;k++)
                a.compute(a.work[p/panels],4*(p%panels+k),static_cast<float*>(dst->data));
        }
#ifdef INKLING_PLACE
        if(!ith && a.placement)a.placement->join(a,static_cast<float*>(dst->data));
#endif
    }
    T gate(ggml_context *c,int l,T weights,T x,T ids,T scale){
        require(l>=0 && l<24 && weights->ne[0]==H && weights->ne[1]==H &&
                weights->ne[2]==E && ggml_is_contiguous(weights) &&
                x->type==GGML_TYPE_F32 && x->ne[0]==H && x->ne[1]==1 && (x->ne[2]==N || x->ne[2]==N-1) && x->ne[3]==1 &&
                ggml_is_contiguous(x) && ids->type==GGML_TYPE_I32 &&
                ids->ne[0]==8 && ids->ne[1]==x->ne[2] && ggml_nelements(ids)==8*x->ne[2],"adaptive layout");
        require(!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==E &&
                ggml_is_contiguous(scale)),"adaptive scales");
        rows=x->ne[2];layer=l;w=weights;scales=scale;
        auto cold=ggml_map_custom2(c,ggml_cont(c,ids),x,mask,1,this);
        auto y=ggml_mul_mat_id_ext(c,w,x,cold,scale,nullptr);
        require(ggml_is_contiguous(y),"adaptive output");
        return ggml_map_custom2_inplace(c,y,cold,fill,GGML_N_TASKS_MAX,this);
    }
};
