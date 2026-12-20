// SPDX-License-Identifier: AGPL-3.0-only
// One immutable Bonsai graph. Requests are serial and do not share recurrent state.
#include "llama.h"
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <dlfcn.h>
#include <sched.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Json = nlohmann::json;
using Submit = int(*)(int,int,const void*,const void*,float*);
static Submit gpu;
static bool failed;
static std::array<unsigned,5> calls;
static unsigned pairs, submissions;

static int submit(int group,int rows,const void *w,const void *q,float *out) {
    if (!gpu(group,rows,w,q,out)) {
        failed=true;
        return 0;
    }
    if (!out) ++submissions;
    else if (group==5) { calls[0]+=2; ++pairs; }
    else if (group==6) { ++calls[2]; ++calls[3]; ++pairs; }
    else ++calls[group];
    return 1;
}

struct Digest {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    Digest() {
        if (!ctx || EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)
            throw std::runtime_error("digest initialization");
    }
    void add(const void *p,size_t n) {
        if (EVP_DigestUpdate(ctx.get(),p,n)!=1) throw std::runtime_error("digest input");
    }
    std::string hex() {
        unsigned char bytes[32];
        if (EVP_DigestFinal_ex(ctx.get(),bytes,nullptr)!=1) throw std::runtime_error("digest");
        std::string s;
        const char *table="0123456789abcdef";
        for (auto v:bytes) { s+=table[v>>4]; s+=table[v&15]; }
        return s;
    }
};

static void verify_model(const char *file) {
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    if (!f || f.tellg()!=2556640128LL) throw std::runtime_error("expected Bonsai 9B Q2_0");
    f.seekg(0);
    Digest d;
    std::vector<char> buf(1<<20);
    while (f.read(buf.data(),buf.size()) || f.gcount()) d.add(buf.data(),f.gcount());
    if (!f.eof() || d.hex()!="1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d")
        throw std::runtime_error("model revision mismatch");
}

static int bounded(const Json &v,int lo,int hi) {
    if (!v.is_number_integer() || v<lo || v>hi) throw std::invalid_argument("integer out of range");
    return v.get<int>();
}

static std::vector<llama_token> prompt(const Json &req,const llama_vocab *vocab) {
    std::vector<llama_token> ids;
    if (req.contains("tokens")==req.contains("prompt"))
        throw std::invalid_argument("supply prompt or tokens");
    if (req.contains("tokens")) {
        const auto &v=req.at("tokens");
        if (!v.is_array() || v.size()>2048) throw std::invalid_argument("invalid tokens");
        for (auto &t:v) ids.push_back(bounded(t,0,llama_vocab_n_tokens(vocab)-1));
    } else {
        const auto &s=req.at("prompt").get_ref<const std::string&>();
        if (s.size()>65536) throw std::invalid_argument("prompt too large");
        ids.resize(2048);
        int n=llama_tokenize(vocab,s.data(),s.size(),ids.data(),ids.size(),false,false);
        if (n<0) throw std::invalid_argument("context exceeded");
        ids.resize(n);
    }
    if (ids.empty()) throw std::invalid_argument("empty input");
    return ids;
}

static int64_t stamp(clockid_t clock) {
    timespec t;
    if (clock_gettime(clock,&t)) throw std::runtime_error("clock");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

struct Timer {
    bool enabled;
    int64_t wall=0, cpu=0;
    void start() {
        if (enabled) { cpu-=stamp(CLOCK_PROCESS_CPUTIME_ID); wall-=stamp(CLOCK_MONOTONIC); }
    }
    void stop() {
        if (enabled) { wall+=stamp(CLOCK_MONOTONIC); cpu+=stamp(CLOCK_PROCESS_CPUTIME_ID); }
    }
};

static Json generate(const Json &req,llama_context *ctx,const llama_vocab *vocab,
                     int (*mode)(int),bool automatic) {
    auto in=prompt(req,vocab);
    int limit=req.contains("max_tokens")?bounded(req.at("max_tokens"),1,2048):16;
    if (in.size()+limit>2048) throw std::invalid_argument("context exceeded");
    const bool audit=req.value("audit",false);
    const bool cpu=req.value("cpu",false);
    const int n=in.size(), nv=llama_vocab_n_tokens(vocab);
    const auto decode=req.value("decode",std::string("auto"));
    if (decode!="auto" && decode!="cpu" && decode!="mali" && decode!="check" && decode!="paired" && decode!="paired-check" && decode!="joint" && decode!="joint-check")
        throw std::invalid_argument("invalid decode mode");
    const bool timing=req.value("timing",false);
    Timer pre{timing}, gen{timing};
    int policy=2;
    if (automatic && !cpu && gpu && !failed) {
        if (n==64) policy=4;
        if (n==32 || n==128) policy=3;
    }
    llama_memory_clear(llama_get_memory(ctx),true);
    calls={};
    mode(policy);
    pre.start();
    for (int i=0;i<n;i+=128) {
        if (llama_decode(ctx,llama_batch_get_one(in.data()+i,std::min(128,n-i))))
            throw std::runtime_error("prefill failed");
    }
    pre.stop();
    const auto pre_calls=calls;
    const bool pre_failed=failed;
    calls={};
    pairs=submissions=0;
    const bool joint=decode=="joint" || decode=="joint-check";
    const bool paired=joint || decode=="paired" || decode=="paired-check";
    const bool single=automatic && !cpu && gpu && !failed &&
                      (paired || decode=="mali" || decode=="check");
    const bool verify=decode=="joint-check" || decode=="check" || decode=="paired-check";
    mode(single?(joint?9:paired?7:5)+int(verify):2);
    std::vector<llama_token> out;
    Digest digest;
    for (int i=0;i<limit;i++) {
        const float *logits=llama_get_logits_ith(ctx,-1);
        if (!logits || !std::all_of(logits,logits+nv,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("invalid logits");
        if (audit) digest.add(logits,nv*sizeof(float));
        llama_token id=std::max_element(logits,logits+nv)-logits;
        out.push_back(id);
        if (llama_vocab_is_eog(vocab,id) || i+1==limit) break;
        gen.start();
        if (llama_decode(ctx,llama_batch_get_one(&id,1))) throw std::runtime_error("decode failed");
        gen.stop();
    }
    std::vector<char> text(4096);
    auto render=[&](){return llama_detokenize(vocab,out.data(),out.size(),text.data(),text.size(),true,false);};
    int len=render();
    if (len<0) { text.resize(-len); len=render(); }
    if (len<0) throw std::runtime_error("detokenize failed");
    const char *path=policy==4?"B":policy==3?"R":"cpu";
    if (pre_failed && policy>=3) path="cpu-recovery";
    Json response={{"text",std::string(text.data(),len)},{"tokens",out},{"prompt_tokens",n},
                   {"path",path},{"mali_calls",pre_calls},{"mali_disabled",!gpu || failed}};
    response["decode_calls"]=calls;
    response["decode_pairs"]=pairs;
    response["decode_submissions"]=submissions;
    response["decode_path"]=out.size()==1?"none":!single?"cpu":failed?"cpu-recovery":"mali";
    if (timing) response["forward_ns"]={pre.wall,gen.wall,pre.cpu,gen.cpu};
    if (audit) response["logits_sha256"]=digest.hex();
    return response;
}

int main(int argc,char **argv) try {
    if (argc!=4) throw std::runtime_error("use the bonsai launcher");
    cpu_set_t set, allowed;
    CPU_ZERO(&allowed);
    for (int i=4;i<=7;i++) CPU_SET(i,&allowed);
    if (sched_getaffinity(0,sizeof(set),&set)) throw std::runtime_error("get affinity");
    cpu_set_t inside;
    CPU_AND(&inside,&set,&allowed);
    if (!CPU_EQUAL(&set,&inside)) throw std::runtime_error("worker outside A76 set");
    verify_model(argv[1]);
    llama_backend_init();
    auto mode=reinterpret_cast<int(*)(int)>(dlsym(RTLD_DEFAULT,"tb_mode"));
    auto install=reinterpret_cast<void(*)(Submit)>(dlsym(RTLD_DEFAULT,"tb_install"));
    if (!mode || !install) throw std::runtime_error("wrong CPU backend");
    const bool automatic=std::string(argv[2])=="auto";
    if (automatic) {
        void *lib=dlopen(argv[3],RTLD_NOW|RTLD_LOCAL);
        if (lib) gpu=reinterpret_cast<Submit>(dlsym(lib,"bonsai_submit"));
        if (!gpu) std::cerr<<"Mali plugin unavailable, using CPU\n";
    }
    install(gpu?submit:nullptr);
    auto p=llama_model_default_params();
    p.n_gpu_layers=0; p.use_extra_bufts=false; p.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto model=llama_model_load_from_file(argv[1],p);
    if (!model) throw std::runtime_error("model load failed");
    auto vocab=llama_model_get_vocab(model);
    auto cp=llama_context_default_params();
    cp.n_ctx=2048; cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=4; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx) throw std::runtime_error("context allocation failed");
    for (std::string line;std::getline(std::cin,line);) {
        Json response;
        try {
            response=generate(Json::parse(line),ctx,vocab,mode,automatic);
        } catch (const Json::exception &) {
            response={{"error","invalid JSON request"}};
        } catch (const std::invalid_argument &e) {
            response={{"error",e.what()}};
        }
        std::cout<<response.dump(-1,' ',false,Json::error_handler_t::replace)<<std::endl;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
