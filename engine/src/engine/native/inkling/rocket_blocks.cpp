// SPDX-License-Identifier: AGPL-3.0-only
// Fixed T5.8 fixture. Use under the same hardware monitor as rocket_probe.cpp.
#define main single_projection_main
#include "rocket_probe.cpp"
#undef main
#include <array>

namespace {
constexpr int G=72, M=109, P=112, N=2304, K=32;
struct Bank58 {
    void *ctx=nullptr;
    std::array<void*,G> packs{};
    ~Bank58(){
        for(auto p:packs)if(p)g1w8_rocket_i8_weights_free(ctx,p);
        if(ctx)g1w8_rocket_i8_ctx_free(ctx);
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    std::string mode(argv[1]);
    bool device=mode=="rocket" || mode=="paired";
    bool paired=mode=="paired" || mode=="cpu-paired";
    check(device||mode=="cpu"||mode=="cpu-paired","mode");
    const int stride=paired?2:1, cols=N*stride;
    std::vector<int8_t> w(G*N*K),a(G*M*K);
    std::ifstream in(argv[2],std::ios::binary);
    in.read((char*)w.data(),w.size());
    in.read((char*)a.data(),a.size());
    check(in && in.peek()==EOF,"input size");
    std::vector<int32_t> expected(G*M*N),result(G*M*N),tmp(P*cols);
    std::vector<int8_t> packed(G*N*K),acts((G/stride)*P*K);
    auto begin=Clock::now();
    for(int g=0;g<G;++g) {
        auto copy=[&](const int8_t *src,int8_t *dst){
            if(paired)for(int j=16;j<K;++j)check(src[j]==0,"not a padded group");
            std::copy_n(src,paired?16:32,dst+(g%stride)*16);
        };
        for(int i=0;i<M;++i)copy(&a[(g*M+i)*K],&acts[((g/stride)*P+i)*K]);
        for(int r=0;r<N;++r)copy(&w[(g*N+r)*K],&packed[(g*N+r)*K]);
    }
    const double layout=ms(begin);
    Bank58 bank;
    size_t bytes=0;
    begin=Clock::now();
    if(device){
        bank.ctx=g1w8_rocket_i8_ctx_create(3);
        check(bank.ctx,"context");
        for(int g=0;g<G;g+=stride){
            auto &p=bank.packs[g];
            p=g1w8_rocket_i8_weights_pack(bank.ctx,P,K,cols,&packed[g*N*K]);
            check(p,"pack");
            bytes+=g1w8_rocket_i8_weights_bytes(p);
        }
    }
    std::cout<<"prepare "<<layout<<" "<<ms(begin)<<" "<<bytes<<std::endl;
    for(int pass=0;pass<6;++pass){
        begin=Clock::now();
#pragma omp parallel for num_threads(4) schedule(static)
        for(int i=0;i<G*M*N;++i){
            auto x=&a[(i/N)*K],y=&w[(i/(N*M)*N+i%N)*K];
            auto sum=vdotq_s32(vdupq_n_s32(0),vld1q_s8(x),vld1q_s8(y));
            expected[i]=vaddvq_s32(vdotq_s32(sum,vld1q_s8(x+16),vld1q_s8(y+16)));
        }
        double host=ms(begin),calls=0;
        begin=Clock::now();
        for(int g=0;g<G;g+=stride){
            auto x=&acts[g/stride*P*K];
            if(device){
                std::fill(tmp.begin(),tmp.end(),INT32_MIN);
                auto start=Clock::now();
                int rc=g1w8_rocket_matmul_int8_prepacked(bank.ctx,P,K,cols,x,tmp.data(),bank.packs[g]);
                calls+=ms(start);
                check(!rc,"submit");
            } else {
#pragma omp parallel for num_threads(4) schedule(static)
                for(int i=0;i<P*cols;++i){
                    auto y=&packed[(g*N+i%cols)*K];
                    int v=0;
                    for(int j=0;j<K;++j)v+=int(x[i/cols*K+j])*y[j];
                    tmp[i]=v;
                }
            }
            for(int i=0;i<M;++i)for(int j=0;j<stride;++j)
                std::copy_n(&tmp[i*cols+j*N],N,&result[((g+j)*M+i)*N]);
            for(int i=M*cols;i<P*cols;++i)check(tmp[i]==0,"padding");
        }
        double total=ms(begin);
        check(result==expected,"integer mismatch");
        std::cout<<"pair "<<host<<" "<<calls<<" "<<total<<std::endl;
    }
    uint64_t stats[2]{};g1w8_ledger(stats);
    check(stats[0]==uint64_t(device?6*3*G/stride:0) && stats[1]>=stats[0],"job count");
    std::ofstream out(argv[3],std::ios::binary);
    out.write((char*)result.data(),result.size()*4);
    out.close();
    check(out.good(),"result write");
    std::cout<<"jobs "<<stats[0]<<" "<<stats[1]<<std::endl;
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
