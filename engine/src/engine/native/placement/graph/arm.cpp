// SPDX-License-Identifier: AGPL-3.0-only
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <vector>

static void check(bool v,const char *reason){
    if(!v){fprintf(stderr,"STOP %s\n",reason);exit(1);}
}
struct Time {
    long wall,cpu;
    static long ns(clockid_t id){
        timespec t;
        check(!clock_gettime(id,&t),"clock");
        return t.tv_sec*1000000000L+t.tv_nsec;
    }
    static Time now(){return {ns(CLOCK_MONOTONIC),ns(CLOCK_PROCESS_CPUTIME_ID)};}
    Time operator-(Time b)const{return {wall-b.wall,cpu-b.cpu};}
};
static long peak(){
    rusage r{};
    check(!getrusage(RUSAGE_SELF,&r),"rss");
    return r.ru_maxrss;
}
struct Record {
    std::vector<float> logits;
    std::vector<llama_token> ids;
    std::string text;
};
struct Graph {
    llama_model *model;
    llama_context *ctx;
    const llama_vocab *vocab;
    Graph(const char *file,bool extra){
        auto t=Time::now();
        auto p=llama_model_default_params();
        p.n_gpu_layers=0;
        p.use_extra_bufts=extra;
        p.load_mode=LLAMA_LOAD_MODE_MMAP;
        model=llama_model_load_from_file(file,p);
        check(model,"load");
        vocab=llama_model_get_vocab(model);
        auto loaded=Time::now()-t;
        auto c=llama_context_default_params();
        c.n_ctx=2048;c.n_batch=c.n_ubatch=128;
        c.n_threads=c.n_threads_batch=4;
        ctx=llama_init_from_model(model,c);
        check(ctx,"context");
        auto init=Time::now()-t;
        printf("init %d %ld %ld %ld %ld %ld\n",extra,loaded.wall,loaded.cpu,init.wall,init.cpu,peak());
    }
    ~Graph(){llama_free(ctx);llama_model_free(model);}
    Graph(const Graph&)=delete;
};
static void test(const char *file,std::string name,const char *path,const std::string &action){
    bool solo=action=="base"||action=="packed";
    check(solo||action=="probe"||action=="full","action");
    bool lx=name=="lxask";
    check(lx||name=="qwen"||name=="gemma","model");
    std::string prompts[]={
        "At the entrance to the harbour the wind had shifted during the night. The captain looked at the chart, checked the tide and asked the crew to prepare for the last part of the journey. The first thing they did was",
        "In un orto di montagna le prime piogge di settembre hanno lasciato il terreno umido. Prima di raccogliere le verdure e preparare le aiuole per la stagione fredda, il giardiniere ha deciso di"};
    if(lx){
        std::ifstream f(path);
        std::string system;
        check(bool(std::getline(f,system))&&!system.empty(),"system");
        for(int i=0;i<2;++i)prompts[i]="<|im_start|>system\n"+system+
            "<|im_end|>\n<|im_start|>user\nQuestion: "+
            (i?"show disk space in human readable format":"show the current date")+
            "<|im_end|>\n<|im_start|>assistant\n";
    }
    auto setting=std::getenv("RK_ARM_MAPPED");
    int direct=setting?std::atoi(setting):0;
    check(!setting || !strcmp(setting,"1") || !strcmp(setting,"2"),"mapped selection");
    auto select=reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT,"rk_arm_set"));
    if(direct)check(select && !lx,"mapped Q8 backend");
    Graph base(file,!direct && action=="packed");
    std::unique_ptr<Graph> second;
    if(!solo)second=std::make_unique<Graph>(file,!direct);
    auto &candidate=solo?base:*second;
    int nv=llama_vocab_n_tokens(base.vocab);
    check(nv==llama_vocab_n_tokens(candidate.vocab),"vocab");
    auto run=[&](Record &ref,int q,int rows,int limit,int rep,int mode){
        Graph &g=mode?candidate:base;
        if(direct)select(mode?direct:0);
        printf("enter %d %d %d %d %d\n",q,rows,limit,rep,mode);
        Record a;
        a.logits.resize(size_t(limit)*nv);
        auto t=Time::now();
        llama_memory_clear(llama_get_memory(g.ctx),true);
        std::vector<llama_token> ids(2048);
        int n=llama_tokenize(g.vocab,prompts[q].data(),prompts[q].size(),ids.data(),2048,true,lx);
        check(n>1&&n+limit<=2048,"tokens");
        if(rows){
            for(int j=n;j<rows;j++)ids[j]=ids[j%n];
            n=rows;
        }
        auto s=llama_sampler_chain_init(llama_sampler_chain_default_params());
        if(lx)llama_sampler_chain_add(s,llama_sampler_init_penalties(nv,64,1.1f,0,0));
        llama_sampler_chain_add(s,llama_sampler_init_greedy());
        auto pre=Time::now();
        for(int j=0;j<n;j+=128)check(!llama_decode(g.ctx,llama_batch_get_one(ids.data()+j,std::min(128,n-j))),"prefill");
        pre=Time::now()-pre;
        Time dec{},first{};
        for(int j=0;j<limit;j++){
            auto v=llama_get_logits_ith(g.ctx,-1);
            check(v,"logits");
            memcpy(a.logits.data()+size_t(j)*nv,v,nv*4);
            auto id=llama_sampler_sample(s,g.ctx,-1);
            if(!j)first=Time::now()-t;
            a.ids.push_back(id);
            if(llama_vocab_is_eog(g.vocab,id))break;
            char text[4096];
            int len=llama_token_to_piece(g.vocab,id,text,sizeof(text),0,false);
            check(len>=0,"piece");
            a.text.append(text,len);
            if(j+1==limit)break;
            auto at=Time::now();
            check(!llama_decode(g.ctx,llama_batch_get_one(&id,1)),"decode");
            auto dt=Time::now()-at;
            dec.wall+=dt.wall;dec.cpu+=dt.cpu;
        }
        llama_sampler_free(s);
        auto total=Time::now()-t;
        a.logits.resize(a.ids.size()*nv);
        check(std::all_of(a.logits.begin(),a.logits.end(),[](float v){return std::isfinite(v);}),"finite");
        if(ref.ids.empty()){
            check(!mode||solo,"reference");
            ref=a;
        }else if(a.ids!=ref.ids||a.text!=ref.text||a.logits.size()!=ref.logits.size()||
                 memcmp(a.logits.data(),ref.logits.data(),a.logits.size()*4)){
            size_t diff=0;
            for(size_t j=0;j<std::min(a.logits.size(),ref.logits.size());j++)
                diff+=memcmp(&a.logits[j],&ref.logits[j],4)!=0;
            printf("reject %zu %zu %d %d\n",diff,a.logits.size(),a.ids==ref.ids,a.text==ref.text);
            return false;
        }
        printf("arm %d %d %d %d %d %d %zu %ld %ld %ld %ld %ld %ld %ld %ld\n",
            q,rows,limit,rep,mode,n,a.ids.size()-1,pre.wall,dec.wall,total.wall,pre.cpu,dec.cpu,total.cpu,first.wall,peak());
        if(solo){
            // The caller supplies an anonymous private file, checked outside the timer.
            const char *fd=std::getenv("RK_ARM_RESULT_FD");
            check(fd && std::atoi(fd)>=3,"comparison descriptor");
            FILE *raw=fdopen(std::atoi(fd),"wb");
            check(raw,"private comparison fd");
            uint64_t count=a.ids.size();
            check(fwrite(&count,sizeof(count),1,raw)==1 &&
                  fwrite(a.ids.data(),sizeof(llama_token),count,raw)==count &&
                  fwrite(a.logits.data(),sizeof(float),a.logits.size(),raw)==a.logits.size() &&
                  fwrite(a.text.data(),1,a.text.size(),raw)==a.text.size() && !fclose(raw),"record");
        }
        return true;
    };
    Record refs[2];
    int limit=lx?160:17;
    if(solo){
        check(run(refs[0],0,0,limit,0,action=="packed"),"first request");
        return;
    }
    auto pair=[&](Record &ref,int q,int rows,int count,int rep){
        for(int m:{0,1})if(!run(ref,q,rows,count,rep,m^(rep>0&&((rep+q)%2==0))))return false;
        return true;
    };
    if(!pair(refs[0],0,0,limit,0))return;
    if(action=="probe")return;
    for(int rows:{1,4,7}){Record r;if(!pair(r,0,rows,1,0))return;}
    if(!pair(refs[1],1,0,limit,0))return;
    for(int rep=1;rep<=4;rep++)for(int q:{0,1})if(!pair(refs[q],q,0,limit,rep))return;
    if(!lx)for(int q:{0,1}){
        Record r;
        if(!pair(r,q,0,65,0)||!pair(r,q,0,65,1))return;
    }
    for(int rows:{128,256}){
        Record r;
        if(!pair(r,0,rows,1,0)||!pair(r,0,rows,1,1))return;
    }
    puts("identity");
}
int main(int argc,char **argv){
    check(argc==5,"model label prompt probe|full|base|packed");
    setbuf(stdout,nullptr);
    llama_backend_init();
    test(argv[1],argv[2],argv[3],argv[4]);
    llama_backend_free();
}
