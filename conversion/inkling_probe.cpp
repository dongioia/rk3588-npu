// SPDX-License-Identifier: MIT
// Text-only CPU comparison. Keep token IDs in the private run directory.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static rusage usage() {
    rusage u{};
    check(getrusage(RUSAGE_SELF,&u)==0,"usage");
    return u;
}

int main(int argc, char **argv) try {
    check(argc==3, "usage: inkling_probe GGUF CORPUS");
    std::ifstream in(argv[2],std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)),{});
    check(!text.empty() && text.size()<16000000,"corpus");
    int fd=open(argv[1],O_RDONLY);
    check(fd>=0,"model");
    int advised=posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
    close(fd);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts=false;
    auto start=Clock::now();
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model,"load");
    auto vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    std::cout << std::setprecision(17) << "open " << advised << ' ' << seconds(start)
              << ' ' << nv << ' ' << usage().ru_majflt << std::endl;
    std::vector<llama_token> ids(text.size()+16);
    int nt=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,false);
    check(nt>=256,"input");
    for(int i=0;i<256;++i) check(ids[i]>=0 && ids[i]<nv,"token");
    std::ofstream out("input.i32",std::ios::binary);
    out.write(reinterpret_cast<const char*>(ids.data()),256*sizeof(llama_token));
    out.close();
    check(out.good(),"input export");
    for(int width:{2048,4096}) {
        auto cp=llama_context_default_params();
        cp.n_ctx=width;
        cp.n_batch=cp.n_ubatch=128;
        cp.n_threads=cp.n_threads_batch=4;
        auto ctx=llama_init_from_model(model,cp);
        check(ctx && llama_n_ctx(ctx)>=unsigned(width),"context");
        auto b=llama_batch_init(128,0,1);
        auto run=[&](const llama_token *p,int pos,int n,bool all) {
            b.n_tokens=n;
            for(int i=0;i<n;++i) {
                b.token[i]=p[i]; b.pos[i]=pos+i;
                b.n_seq_id[i]=1; b.seq_id[i][0]=0;
                b.logits[i]=all || i==n-1;
            }
            check(llama_decode(ctx,b)==0,"decode");
        };
        auto best=[&](int i) {
            auto a=llama_get_logits_ith(ctx,i);
            check(a,"logits");
            auto top=std::max_element(a,a+nv);
            check(std::isfinite(*top),"nonfinite");
            return llama_token(top-a);
        };
        for(int pass=0;pass<2;++pass) {
            llama_memory_clear(llama_get_memory(ctx),true);
            auto before=usage();
            auto t=Clock::now();
            run(ids.data(),0,128,false);
            llama_token gen[17];
            gen[0]=best(-1);
            double pre=seconds(t);
            t=Clock::now();
            for(int i=0;i<16;++i) {
                run(&gen[i],128+i,1,false);
                gen[i+1]=best(-1);
            }
            double dec=seconds(t);
            auto after=usage();
            std::cout<<"timing "<<width<<' '<<pass<<' '<<pre<<' '<<dec<<' '
                     <<after.ru_majflt-before.ru_majflt<<' '<<after.ru_maxrss<<std::endl;
            std::cout<<"ids";
            for(auto tok:gen) std::cout<<' '<<tok;
            std::cout<<std::endl;
            llama_memory_clear(llama_get_memory(ctx),true);
            run(ids.data(),0,127,false);
            run(ids.data()+127,127,128,true);
            int hits=0;
            double nll=0;
            for(int i=0;i<128;++i) {
                int k=best(i),target=ids[128+i];
                auto z=llama_get_logits_ith(ctx,i);
                double sum=0;
                for(int j=0;j<nv;++j) sum+=std::exp(double(z[j])-z[k]);
                nll+=std::log(sum)+double(z[k])-z[target];
                hits+=k==target;
            }
            check(std::isfinite(nll) && nll>=0,"loss");
            std::cout<<"score "<<width<<' '<<pass<<' '<<nll<<' '<<hits<<' '
                     <<usage().ru_maxrss<<std::endl;
        }
        llama_batch_free(b);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
