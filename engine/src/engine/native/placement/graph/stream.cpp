// SPDX-License-Identifier: AGPL-3.0-only
// One serialized test model. Reuse the qualified split and CPU fallback.
#include <pthread.h>
#define STREAM_WORKERS
static bool two_workers;
static pthread_barrier_t park;
#define SPLIT_GRAPH
#define main split_entry
#include "dot.cpp"
#undef main
#include <fstream>
int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    check(argc==4 || argc==5,"model label system [park|all]");
    check(!pthread_barrier_init(&park,nullptr,4),"worker barrier");
    llama_backend_init();
    {
    std::string label=argv[2];
    bool lx=label=="lxask",gpu=label=="gemma"||label=="qwen";
    bool small=label=="smol135"||label=="smol360"||label=="qwen05";
    check(lx||gpu||small||label=="unsloth"||label=="ista","model label");
    if(lx){
        std::ifstream f(argv[3]);
        std::string system;
        check(bool(std::getline(f,system))&&!system.empty(),"system");
        for(int i=0;i<2;++i)prompts[i]="<|im_start|>system\n"+system+
          "<|im_end|>\n<|im_start|>user\nQuestion: "+
          (i?"show disk space in human readable format":"show the current date")+
          "<|im_end|>\n<|im_start|>assistant\n";
    }
    bool extended=argc==5;
    bool parkOnly=extended && std::string(argv[4])=="park";
    check(!extended || (gpu && (parkOnly || std::string(argv[4])=="all")),"comparison");
    Graph g(argv[1],false);
    auto install=reinterpret_cast<void (*)(decltype(&split))>(dlsym(RTLD_DEFAULT,"install_pair"));
    auto select=reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT,"rk_arm_set"));
    auto measure=reinterpret_cast<void (*)(int,int,long long*)>(dlsym(RTLD_DEFAULT,"rk_measure"));
    auto hits=reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT,"rk_hits"));
    check(hits && install && select && measure,"library");
    int nv=llama_vocab_n_tokens(g.vocab);
    Record refs[2];
    auto run=[&](int i,int mode,int r){
        printf("enter %d %d %d\n",i,mode,r);
        jobs=uploads=0;
        two_workers=mode==6 || (extended && mode>=4);
        reject=mode==4;
        install(nullptr);
        select(gpu?2:0);
        auto s=llama_sampler_chain_init(llama_sampler_chain_default_params());
        if(lx)llama_sampler_chain_add(s,llama_sampler_init_penalties(nv,64,1.1f,0,0));
        llama_sampler_chain_add(s,llama_sampler_init_greedy());
        int limit=lx?160:(gpu||small)?17:9;
        Record a;
        a.logits.resize(size_t(limit)*nv);
        auto t=Time::now();
        llama_memory_clear(llama_get_memory(g.ctx),true);
        llama_token ids[128];
        int n=llama_tokenize(g.vocab,prompts[i].data(),prompts[i].size(),ids,128,true,lx);
        check(n>=7,"prompt");
        if(!gpu&&!lx&&!small)n=7;
        auto at=Time::now();
        check(!llama_decode(g.ctx,llama_batch_get_one(ids,n)),"prefill");
        auto pre=Time::now()-at;
        bool hybrid=mode>=3;
        if(hybrid)install(split);
        select(mode==2?3:0);
        hits();
        measure(mode==1?1:mode==2?2:0,r==0,nullptr);
        Time decode{};
        for(int j=0;j<limit;j++){
            auto logits=llama_get_logits_ith(g.ctx,-1);
            check(logits,"logits");
            memcpy(a.logits.data()+j*nv,logits,nv*4);
            auto id=llama_sampler_sample(s,g.ctx,-1);
            a.ids.push_back(id);
            if(llama_vocab_is_eog(g.vocab,id))break;
            char text[4096];
            int len=llama_token_to_piece(g.vocab,id,text,sizeof(text),0,false);
            check(len>=0,"piece");
            a.text.append(text,len);
            if(j==limit-1)break;
            at=Time::now();
            check(!llama_decode(g.ctx,llama_batch_get_one(&id,1)),"decode");
            auto dt=Time::now()-at;
            decode.wall+=dt.wall;decode.cpu+=dt.cpu;
        }
        auto total=Time::now()-t;
        long long times[8];
        measure(0,0,times);
        install(nullptr);
        llama_sampler_free(s);
        int steps=a.ids.size()-1;
        check(lx?llama_vocab_is_eog(g.vocab,a.ids.back()):(steps==limit-1 || (small && steps>0)),"completion");
        a.logits.resize(a.ids.size()*nv);
        check(std::all_of(a.logits.begin(),a.logits.end(),[](float v){return std::isfinite(v);}),"finite");
        auto &ref=refs[i];
        if(!mode&&!r)ref=a;
        else check(a.ids==ref.ids && a.text==ref.text &&
                   !memcmp(a.logits.data(),ref.logits.data(),a.logits.size()*4),"identity");
        unsigned pairs=label=="gemma"?34:56;
        check(jobs==((mode==3 || mode==6)?steps*pairs:unsigned(mode==4)) && disabled==(mode==4 || mode==5),"coverage");
        check(uploads==(mode==3 && !r && !i?pairs:0),"residency");
        int count=hits();
        check((mode==2 && gpu)?count>=steps:mode==2 || !count,"tile coverage");
        printf("tiles %d %d %d %d\n",i,mode,r,count);
        printf("stream %d %d %d %d %d %u %u %ld %ld %ld %ld %ld %ld %ld",i,mode,r,n,steps,jobs,uploads,
            pre.wall,decode.wall,total.wall,pre.cpu,decode.cpu,total.cpu,peak());
        for(auto v:times)printf(" %lld",v);
        puts("");
    };
    std::vector<int> modes={0,1,2};
    if(parkOnly)modes={0};
    if(gpu)modes.push_back(3);
    if(extended)modes.push_back(6);
    int paths=modes.size();
    for(int i:{0,1})for(int m:modes)run(i,m,0);
    for(int r=1;r<=(extended?3:paths);r++)for(int i:{0,1})for(int j=0;j<paths;j++)
        run(i,modes[(r-1+(i?paths-1-j:j))%paths],r);
    if(gpu){run(0,4,0);run(1,5,0);}
    banks.clear();
    }
    pthread_barrier_destroy(&park);
    llama_backend_free();
    puts("identity");
}
