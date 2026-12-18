// SPDX-License-Identifier: AGPL-3.0-only
// Q8_0 lane order follows GGML's ARM dot product (see NOTICE).
#define INKLING_TRIAD
#include "stream.cpp"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
extern "C" void* g1w8_rocket_i8_weights_pack_gw(void*,int,int,int,const int8_t*,int);
extern "C" int g1w8_planes(void*,const int8_t*,int32_t*,void*);
namespace {
#include "integer_queue.inc"
constexpr int rows=128, cols=3072, size=rows*cols;
template<class T> void read_exact(std::ifstream &in,std::vector<T> &v){
    require(bool(in.read((char*)v.data(),v.size()*sizeof(T))),"fixture");
}
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool rocket=std::string(argv[1])=="rocket";
    require(rocket || std::string(argv[1])=="host","backend");
    ggml_cpu_init();
    Vec x(rows*H),ref(size),y(size),a(rows*groups),b(cols*groups);
    std::vector<block_q8_0> w(cols*groups),q(rows*groups);
    std::ifstream in(argv[2],std::ios::binary);
    read_exact(in,x);read_exact(in,w);read_exact(in,ref);
    require(in.peek()==EOF,"fixture length");
    auto tr=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    for(int i=0;i<rows;i++)tr->from_float(x.data()+i*H,q.data()+i*groups,H);
    auto gc=ggml_init({32<<20,nullptr,false});
    require(gc,"context");
    auto W=ggml_new_tensor_2d(gc,GGML_TYPE_Q8_0,H,cols);
    auto X=ggml_new_tensor_2d(gc,GGML_TYPE_F32,H,rows);
    memcpy(W->data,w.data(),ggml_nbytes(W));
    memcpy(X->data,x.data(),ggml_nbytes(X));
    auto Y=ggml_mul_mat(gc,W,X);
    auto gf=ggml_new_graph(gc);
    ggml_build_forward_expand(gf,Y);
    auto start=Clock::now();
    for(int r=0;r<3;r++){
        start=Clock::now();
        require(ggml_graph_compute_with_ctx(gc,gf,4)==GGML_STATUS_SUCCESS,"compute");
        std::cout<<"cpu_ms "<<ms(start)<<std::endl;
        require(!memcmp(Y->data,ref.data(),size*4),"cpu");
    }
    ggml_free(gc);
    std::vector<int8_t> weights(cols*H),masked(rows*H);
    for(int j=0;j<cols;j++)for(int g=0;g<groups;g++){
        auto &v=w[j*groups+g];
        memcpy(&weights[j*H+32*g],v.qs,32);
        b[g*cols+j]=ggml_fp16_to_fp32(v.d);
    }
    for(int t=0;t<rows*groups;t++)a[t]=ggml_fp16_to_fp32(q[t].d);
    std::unique_ptr<IntegerQueue> gpu;
    void *ctx=nullptr,*pack=nullptr;
    std::vector<int32_t> raw;
    if(rocket){
        raw.resize(size*groups);
        ctx=g1w8_rocket_i8_ctx_create(3);require(ctx,"ctx");
        pack=g1w8_rocket_i8_weights_pack_gw(ctx,rows,H,cols,weights.data(),32);
        require(pack,"pack");
    }else{
        gpu=std::make_unique<IntegerQueue>(rows,cols,groups);
        for(int j=0;j<cols;j++)for(int k=0;k<H/4;k++)
            memcpy((char*)gpu->ptr[1]+4*(k*cols+j),&weights[j*H+4*k],4);
    }
    Vec v(4*size);
    for(int round=0;round<3;round++){
        auto epoch=Clock::now();
        double device=0;
        for(int l=0;l<4;l++){
            for(int t=0;t<rows*groups;t++){
                auto dest=rocket?&masked[32*t]:(int8_t*)gpu->ptr[0]+32*((t%groups)*rows+t/groups);
                memset(dest,0,32);
                for(int k=4*l;k<32;k+=16)memcpy(dest+k,q[t].qs+k,4);
            }
            start=Clock::now();
            if(rocket)require(!g1w8_planes(ctx,masked.data(),raw.data(),pack),"planes");
            else gpu->dispatch(start);
            device+=ms(start);
            auto dots=rocket?raw.data():(int32_t*)gpu->ptr[2];
            #pragma omp parallel for num_threads(4)
            for(int i=0;i<rows;i++)for(int j=0;j<cols;j+=4){
                int p=i*cols+j;
                float32x4_t acc=vdupq_n_f32(0);
                for(int g=0;g<groups;g++){
                    auto factor=vmulq_n_f32(vld1q_f32(&b[g*cols+j]),a[i*groups+g]);
                    auto dot=vcvtq_f32_s32(vld1q_s32(dots+g*size+p));
                    acc=vmlaq_f32(acc,dot,factor);
                }
                vst1q_f32(&v[l*size+p],acc);
            }
        }
        for(int p=0;p<size;p++){
            auto sum=[&](int i){return (v[i]+v[i+size])+(v[i+2*size]+v[i+3*size]);};
            y[p]=sum(p);
        }
        std::cout<<"round "<<round<<" "<<device<<" "<<ms(epoch)<<std::endl;
        require(!memcmp(y.data(),ref.data(),size*4),"device");
    }
    if(rocket){
        g1w8_rocket_i8_weights_free(ctx,pack);
        g1w8_rocket_i8_ctx_free(ctx);
    }
    std::ofstream out(argv[3],std::ios::binary);
    out.write((char*)y.data(),size*4);out.close();require(out.good(),"output");
    uint64_t counts[8]={};
    g1w8_ledger(counts);
    std::cout<<"jobs "<<counts[0]<<" "<<counts[1]<<std::endl;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
