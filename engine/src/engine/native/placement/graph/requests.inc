// SPDX-License-Identifier: AGPL-3.0-only
struct Stamp {
    uint64_t wall,cpu;
    static uint64_t ns(clockid_t clock){
        timespec ts;
        require(!clock_gettime(clock,&ts),"clock");
        return ts.tv_sec*1000000000ULL+ts.tv_nsec;
    }
    static Stamp now(){return {ns(CLOCK_MONOTONIC),ns(CLOCK_PROCESS_CPUTIME_ID)};}
    Stamp operator-(Stamp a)const{return {wall-a.wall,cpu-a.cpu};}
};
struct Record {
    std::vector<float> logits;
    std::vector<llama_token> tokens;
    std::string answer;
};
static void requests(llama_model *model,llama_context *ctx,std::string label,const char *path,
                     void (*install)(decltype(&project))){
    auto vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    bool lx=label=="lxask",only_cpu=label=="ista";
    std::string prompts[]={
        "At the entrance to the harbour the wind had shifted during the night. The captain looked at the chart, checked the tide and asked the crew to prepare for the last part of the journey. The first thing they did was",
        "In un orto di montagna le prime piogge di settembre hanno lasciato il terreno umido. Prima di raccogliere le verdure e preparare le aiuole per la stagione fredda, il giardiniere ha deciso di"};
    if(lx){
        std::ifstream f(path);
        std::string system;
        require(bool(std::getline(f,system)) && !system.empty(),"lxask system");
        for(int i=0;i<2;i++)prompts[i]="<|im_start|>system\n"+system+
            "<|im_end|>\n<|im_start|>user\nQuestion: "+
            (i?"show disk space in human readable format":"show the current date")+
            "<|im_end|>\n<|im_start|>assistant\n";
    }
    Record ref[2];
    int limit=lx?160:17;
    Record run;
    run.logits.resize(size_t(limit)*nv);
    run.tokens.reserve(limit);
    auto execute=[&](int i,char m,int rep){
        printf("enter %d %c %d\n",i,m,rep);fflush(stdout);
        route=m=='F'||m=='T'?'R':m;
        install(nullptr);
        reject=m=='F';
        host=dispatched=0;
        copied=uploaded=0;
        run.tokens.clear();
        run.answer.clear();
        auto begin=Stamp::now();
        llama_memory_clear(llama_get_memory(ctx),true);
        std::vector<llama_token> ids(2048);
        int n=llama_tokenize(vocab,prompts[i].data(),prompts[i].size(),ids.data(),2048,true,lx);
        require(n>1 && n+limit<=2048,"prompt");
        auto sampler=llama_sampler_chain_init(llama_sampler_chain_default_params());
        if(lx)llama_sampler_chain_add(sampler,llama_sampler_init_penalties(nv,64,1.1f,0,0));
        llama_sampler_chain_add(sampler,llama_sampler_init_greedy());
        auto pre=Stamp::now();
        for(int j=0;j<n;j+=128)
            require(!llama_decode(ctx,llama_batch_get_one(ids.data()+j,std::min(128,n-j))),"prefill");
        pre=Stamp::now()-pre;
        install(m=='C'?nullptr:project);
        Stamp gen{};
        for(int step=0;step<limit;step++){
            auto v=llama_get_logits_ith(ctx,-1);
            require(v,"logits");
            memcpy(run.logits.data()+size_t(step)*nv,v,nv*4);
            auto id=llama_sampler_sample(sampler,ctx,-1);
            run.tokens.push_back(id);
            if(llama_vocab_is_eog(vocab,id))break;
            char text[4096];
            int len=llama_token_to_piece(vocab,id,text,sizeof(text),0,false);
            require(len>=0,"render");
            run.answer.append(text,len);
            if(step+1==limit)break;
            auto t=Stamp::now();
            require(!llama_decode(ctx,llama_batch_get_one(&id,1)),"decode");
            auto dt=Stamp::now()-t;
            gen.wall+=dt.wall;
            gen.cpu+=dt.cpu;
        }
        llama_sampler_free(sampler);
        auto total=Stamp::now()-begin;
        size_t count=run.tokens.size()*nv;
        int steps=run.tokens.size()-1;
        require(steps>0 && (!lx || llama_vocab_is_eog(vocab,run.tokens.back())),"completion");
        require(std::all_of(run.logits.begin(),run.logits.begin()+count,
                            [](float x){return std::isfinite(x);}),"finite");
        if(ref[i].tokens.empty()){
            require(m=='C',"reference first");
            ref[i]=run;
        }else require(run.tokens==ref[i].tokens && run.answer==ref[i].answer &&
                     !memcmp(run.logits.data(),ref[i].logits.data(),count*4),"numerical mismatch");
        if(m=='R'||m=='S'){
            int jobs=lx?28:label=="qwen"?56:label=="gemma"?34:only_cpu?0:enable_mixed?48:30;
            fprintf(stderr,"jobs %d host %d steps %d failed %d\n",dispatched,host,steps,failed);
            require(!failed && dispatched==steps*jobs && host==steps*(only_cpu?48:label=="unsloth"?6:0),"coverage");
            require((m=='S' && jobs?copied>0:copied==0) && (!rep || !uploaded),"weight reuse");
        }
        if(m=='F'||m=='T')require(failed && dispatched==(m=='F'),"recovery");
        printf("verified %d %c %d %d %d %d %d %d %lu %lu %lu %lu %lu %lu %lu %lu\n",
               i,m,rep,n,steps,nv,dispatched,host,uploaded,copied,
               pre.wall,gen.wall,total.wall,pre.cpu,gen.cpu,total.cpu);
        fflush(stdout);
    };
    for(int i=0;i<2;i++){
        execute(i,'C',0);
        if(!only_cpu)execute(i,'S',0);
        execute(i,'R',0);
    }
    for(int r=1;r<=3;r++)for(int i=0;i<2;i++){
        std::string order=only_cpu?"CR":"CSR";
        std::rotate(order.begin(),order.begin()+(r-1)%order.size(),order.end());
        if(i)std::reverse(order.begin(),order.end());
        for(char m:order)execute(i,m,r);
    }
    if(!only_cpu){execute(0,'F',0);execute(0,'T',0);}
}
