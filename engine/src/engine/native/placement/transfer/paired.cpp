// SPDX-License-Identifier: AGPL-3.0-only
#include <vulkan/vulkan.h>
#include "ggml-cpu.h"
#include "gguf.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "triad_spv.h"
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void require(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}
#define INKLING_PLACE
#include "paired_queue.inc"

static int bits(float f){int i;memcpy(&i,&f,4);return i;}
static void pack8(const block_q8_0 *p,int *dst,int stride){
    for(int b=0;b<72;b++){
        for(int k=0;k<8;k++)memcpy(dst+(9*b+k)*stride,p[b].qs+4*k,4);
        dst[(9*b+8)*stride]=bits(ggml_fp16_to_fp32(p[b].d));
    }
}
static void pack4(const block_q4_K *p,int *dst,int stride){
    for(int b=0;b<6;b++,dst+=42*stride){
        for(int k=0;k<32;k++)memcpy(dst+k*stride,p[b].qs+4*k,4);
        auto s=p[b].scales;
        for(int g=0;g<8;g++){
            int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            int bias=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            dst[(32+g)*stride]=scale+256*bias;
        }
        dst[40*stride]=bits(ggml_fp16_to_fp32(p[b].data.data.dmin));
        dst[41*stride]=bits(ggml_fp16_to_fp32(p[b].data.data.d));
    }
}
static void pack_input(const block_q8_K *p,int *dst){
    for(int b=0;b<6;b++,dst+=73){
        memcpy(dst,p[b].qs,256);
        for(int g=0;g<8;g++)dst[64+g]=p[b].bsums[2*g]+p[b].bsums[2*g+1];
        dst[72]=bits(p[b].d);
    }
}

int main(int argc,char **argv) {
    require(argc==3,"file and shape");
    bool ink=std::string(argv[2])=="inkling";
    require(ink || std::string(argv[2])=="lxask","model");
    int k=ink?2304:1536,n=ink?3072:8960;
    auto type=ink?GGML_TYPE_Q8_0:GGML_TYPE_Q4_K;
    ggml_cpu_init();
    ggml_context *ctx=nullptr;
    auto g=gguf_init_from_file(argv[1],{true,&ctx});
    require(g && ctx,"GGUF");
    auto file=fopen(argv[1],"rb");
    require(file,"weights");
    auto traits=ggml_get_type_traits_cpu(type);
    auto quant=ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float;
    auto stride=ggml_row_size(type,k);
    std::vector<unsigned char> w(2*n*stride),q(ggml_row_size(traits->vec_dot_type,k));
    std::vector<float> x(k),ref(2*n),out(2*n);
    std::unique_ptr<IntegerQueue> queue;
    try { queue=std::make_unique<IntegerQueue>(1,2*n,ink?72:50,1); }
    catch (const std::exception &) { queue.reset(); }
    int layers=0;
    for(int l=0;l<(ink?24:28);l++){
        auto prefix="blk."+std::to_string(l)+".";
        auto a=prefix+(ink?"attn_q.weight":"ffn_gate.weight");
        auto b=prefix+(ink?"attn_gate.weight":"ffn_up.weight");
        int part=0;
        for(auto &name:{a,b}){
            auto t=ggml_get_tensor(ctx,name.c_str());
            require(t && t->ne[0]==k && t->ne[1]==n && ggml_nelements(t)==k*n,"shape");
            if(t->type!=type) break;
            auto id=gguf_find_tensor(g,name.c_str());
            require(id>=0 && ggml_nbytes(t)==n*stride,"layout");
            require(!fseeko(file,gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id),SEEK_SET),"seek");
            require(fread(w.data()+part*n*stride,stride,n,file)==size_t(n),"read");
            part++;
        }
        if(part!=2)continue;
        if(queue) for(int j=0;j<2*n;j++){
            auto dst=static_cast<int*>(queue->ptr[1])+j;
            if(ink)pack8((block_q8_0*)(w.data()+j*stride),dst,2*n);
            else pack4((block_q4_K*)(w.data()+j*stride),dst,2*n);
        }
        for(int trial=0;trial<2;trial++){
            for(int i=0;i<k;i++)x[i]=float(((i+1)*(l+17+trial*43))%509-254)/(trial?17.f:253.f);
            quant(x.data(),q.data(),k);
            auto cpu=[&](float *y){
                for(int j=0;j<2*n;j++)traits->vec_dot(k,y+j,0,w.data()+stride*j,0,q.data(),0,1);
            };
            cpu(ref.data());
            auto run=[&](bool reject){
                if(queue)try{
                    auto input=static_cast<int*>(queue->ptr[0]);
                    if(ink)pack8((block_q8_0*)q.data(),input,1);
                    else pack_input((block_q8_K*)q.data(),input);
                    queue->submit_work();
                    queue->finish_work();
                    if(ink)memcpy(out.data(),queue->ptr[2],out.size()*4);
                    else {
                        const auto sums=static_cast<const int*>(queue->ptr[2]);
                        const auto act=(const block_q8_K*)q.data();
                        for(int j=0;j<2*n;j++){
                            auto block=(const block_q4_K*)(w.data()+stride*j);
                            float y=0;
                            for(int b=0;b<6;b++){
                                float mn=act[b].d*ggml_fp16_to_fp32(block[b].data.data.dmin);
                                float d=act[b].d*ggml_fp16_to_fp32(block[b].data.data.d);
                                y=std::fma(-mn,float(sums[4*b*n+j]),y);
                                y=std::fma(d,float(sums[(4*b+2)*n+j]),y);
                            }
                            out[j]=y;
                        }
                    }
                    if(!reject)return true;
                    std::fill(out.begin(),out.end(),NAN);
                }catch(const std::exception &){queue.reset();}
                cpu(out.data());
                return false;
            };
            bool sent=run(false);
            for(int j=0;j<2*n;j++)if(!std::isfinite(ref[j]) || memcmp(&ref[j],&out[j],4)){
                fprintf(stderr,"mismatch %d %d %d %a %a\n",l,trial,j,ref[j],out[j]);
                return 1;
            }
            require(!memcmp(ref.data(),out.data(),ref.size()*4),"normal output");
            require(sent,"unexpected CPU fallback");
            if(!layers && !trial) {
                require(!run(true) && !memcmp(ref.data(),out.data(),ref.size()*4),"recovery");
                puts("recovered both outputs");
            }
        }
        ++layers;
        printf("verified %s %d %d\n",argv[2],l,4*n);
        fflush(stdout);
    }
    printf("eligible %s %d\n",argv[2],layers);
    fclose(file);
    gguf_free(g);
    ggml_free(ctx);
}
