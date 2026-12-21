// SPDX-License-Identifier: AGPL-3.0-only
// One serialized graph. Four GGML workers share a single pending pair.
#include <map>
struct Bank {
    std::unique_ptr<IntegerQueue> queue;
    std::map<std::pair<const void*,const void*>,unsigned> slots;
};
static std::map<int,Bank> banks;
static bool disabled,reject;
static unsigned jobs,uploads;
static IntegerQueue *active;
static block_q8_0 input[B];
static int split(int phase,Tensor a,Tensor b,const void *x,float *left,float *right){
    int n=a->ne[1],width=n+b->ne[1],cut=width/2;
    auto traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if(phase<0){
        if(disabled || a->type!=GGML_TYPE_Q8_0 || b->type!=a->type ||
           a->ne[0]!=K || b->ne[0]!=K ||
           (width!=20480 && width!=18432 && width!=12288))return 0;
        try {
            auto &bank=banks[width];
            int layers=width==20480?34:width==18432?32:24;
            if(!bank.queue)bank.queue=std::make_unique<IntegerQueue>(1,cut,B,layers,3);
            active=bank.queue.get();
            auto &slot=bank.slots[{a->data,b->data}];
            if(!slot){
                if(bank.slots.size()>unsigned(layers))throw std::runtime_error("slots");
                slot=bank.slots.size();
                auto dst=active->weight(slot);
                for(int j=0;j<cut;j++){
                    Tensor t=j<n?a:b;
                    compact(static_cast<const block_q8_0*>(t->data)+(j<n?j:j-n)*B,dst,cut,j);
                }
                uploads++;
            }
            active->cmd=active->recorded[slot];
            ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(static_cast<const float*>(x),input,K);
            pack(input,static_cast<int*>(active->ptr[0]),1);
            active->submit_work();
            return 1;
        }catch(const std::exception &){disabled=true;return 0;}
    }
    int begin=cut+phase*cut/4,end=cut+(phase+1)*cut/4;
#ifdef STREAM_WORKERS
    // The submitting thread can sleep on the fence. Workers 1 and 2
    // take the suffix. All four join before GGML consumes either output.
    if(two_workers){
        begin=end=cut;
        if(phase==1 || phase==2){
            begin=cut+(phase-1)*cut/2;
            end=cut+phase*cut/2;
        }
    }
    struct Join {
        ~Join(){if(two_workers)pthread_barrier_wait(&park);}
    } join;
#endif
    for(int j=begin;j<end;j++){
        int r=j<n?j:j-n;
        auto w=static_cast<const block_q8_0*>((j<n?a:b)->data);
        traits->vec_dot(K,(j<n?left:right)+r,0,w+r*B,0,input,0,1);
    }
    if(!phase){
        try {active->finish_work();}
        catch(const std::exception &){disabled=true;return 0;}
        jobs++;
        if(reject){disabled=true;return 0;}
        auto y=static_cast<float*>(active->ptr[2]);
        memcpy(left,y,std::min(cut,n)*4);
        if(cut>n)memcpy(right,y+n,(cut-n)*4);
    }
    return 1;
}
static void full(const char *file,bool isGemma){
    Graph g(file,false);
    auto install=reinterpret_cast<void (*)(decltype(&split))>(dlsym(RTLD_DEFAULT,"install_pair"));
    auto select=reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT,"rk_arm_set"));
    check(install && select,"split library");
    auto nv=llama_vocab_n_tokens(g.vocab);
    Record refs[2];
    auto run=[&](int i,int mode,int r){
        printf("enter %d %d %d\n",i,mode,r);
        jobs=uploads=0;
        reject=mode==3;
        install(nullptr);
        select(mode?2:0);
        Record a;
        a.logits.resize(17*nv);
        auto t=Time::now();
        llama_memory_clear(llama_get_memory(g.ctx),true);
        llama_token ids[128];
        int n=llama_tokenize(g.vocab,prompts[i].data(),prompts[i].size(),ids,128,true,false);
        auto s=llama_sampler_init_greedy();
        auto start=Time::now();
        check(n>1 && !llama_decode(g.ctx,llama_batch_get_one(ids,n)),"prompt");
        auto pre=Time::now()-start;
        if(mode>=2)install(split);
        Time decode{};
        for(int j=0;j<17;j++){
            auto logits=llama_get_logits_ith(g.ctx,-1);
            check(logits,"logits");
            memcpy(a.logits.data()+j*nv,logits,nv*4);
            auto id=llama_sampler_sample(s,g.ctx,-1);
            check(!llama_vocab_is_eog(g.vocab,id),"early stop");
            a.ids.push_back(id);
            char text[4096];
            int len=llama_token_to_piece(g.vocab,id,text,sizeof(text),0,false);
            check(len>=0,"piece");
            a.text.append(text,len);
            if(j==16)break;
            auto at=Time::now();
            check(!llama_decode(g.ctx,llama_batch_get_one(&id,1)),"decode");
            auto dt=Time::now()-at;
            decode.wall+=dt.wall;decode.cpu+=dt.cpu;
        }
        llama_sampler_free(s);
        auto total=Time::now()-t;
        install(nullptr);
        check(std::all_of(a.logits.begin(),a.logits.end(),[](float v){return std::isfinite(v);}),"finite");
        auto &ref=refs[i];
        if(!mode)ref=a;
        else check(a.ids==ref.ids && a.text==ref.text &&
                   !memcmp(a.logits.data(),ref.logits.data(),a.logits.size()*4),"identity");
        unsigned pairs=isGemma?34:56;
        check(jobs==(mode==2?16*pairs:unsigned(mode==3)) && disabled==(mode>=3),"coverage");
        check(uploads==(mode==2 && !r && !i?pairs:0),"residency");
        printf("graph %d %d %d %d %u %u %ld %ld %ld %ld %ld %ld %ld\n",
            i,mode,r,n,jobs,uploads,pre.wall,decode.wall,total.wall,pre.cpu,decode.cpu,total.cpu,peak());
    };
    for(int i:{0,1})for(int mode:{0,1,2})run(i,mode,0);
    for(int r=1;r<=4;r++)for(int i:{0,1})for(int j:{0,1})run(i,1+(j^((r+i)&1)),r);
    run(0,3,0);
    run(1,4,0);
    banks.clear();
}
int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    check(argc==3,"model label");
    llama_backend_init();
    full(argv[1],std::string(argv[2])=="gemma");
    llama_backend_free();
    puts("identity");
}
