// SPDX-License-Identifier: AGPL-3.0-only
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include "triad_spv.h"
#define INKLING_PLACE
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
#include "integer_queue.inc"

// The two projections share a signed activation. Their scales stay independent.
struct Rows {
    static constexpr int K=2560;
    int n=0,bits=0;
    std::unique_ptr<IntegerQueue> gpu;
    bool failed=false;
    std::vector<uint32_t> packed;
    std::vector<float> scale;
    void load(int width,int precision){
        require(width>0 && width<=20480 && width%64==0 &&
                (precision==4 || precision==8),"shape");
        if(n!=width)gpu.reset();
        n=width;
        bits=precision;
        packed.resize(size_t(n)*K*bits/32);
        scale.resize(n);
        require(fread(packed.data(),4,packed.size(),stdin)==packed.size(),"packed");
        require(fread(scale.data(),4,n,stdin)==size_t(n),"scales");
        for(auto v:scale)require(v>0 && std::isfinite(v),"scale");
        if(!failed)try{
            if(!gpu)gpu=std::make_unique<IntegerQueue>(1,n,72,1);
            auto dst=static_cast<uint32_t*>(gpu->ptr[1]);
            int words=K*bits/32;
            for(int j=0;j<n;j++)for(int i=0;i<words;i++)dst[i*n+j]=packed[j*words+i];
        }catch(const std::exception &){failed=true;}
    }
    void cpu(const int8_t *x,int *y)const{
        const int per=32/bits;
        const int bias=1<<(bits-1);
        for(int j=0;j<n;j++){
            int sum=0;
            const auto row=packed.data()+j*(K/per);
            for(int i=0;i<K/per;i++){
                auto v=row[i];
                for(int t=0;t<per;t++){
                    int code=int(v&(2*bias-1))-bias;
                    sum+=code*x[i*per+t];
                    v>>=bits;
                }
            }
            y[j]=sum;
        }
    }
    bool run(const int8_t *x,int *y,bool reject=false){
        if(!failed)try{
            memcpy(gpu->ptr[0],x,K);
            static_cast<int*>(gpu->ptr[0])[K/4]=bits;
            gpu->submit_work();
            gpu->finish_work();
            memcpy(y,gpu->ptr[2],n*4);
            if(!reject)return true;
            std::fill(y,y+n,INT32_MIN);
            failed=true;
        }catch(const std::exception &){failed=true;}
        cpu(x,y);
        return false;
    }
};

int main(){
    Rows rows;
    int32_t header[3];
    int pairs=0;
    while(fread(header,4,3,stdin)==3){
        int a=header[0],b=header[1];
        require(a>0 && a<=10240 && b>0 && b<=10240,"columns");
        rows.load(a+b,header[2]);
        std::vector<int> ref(a+b),out(a+b);
        int8_t x[Rows::K];
        for(int trial=0;trial<2;trial++){
            for(int i=0;i<Rows::K;i++)x[i]=int((i*43+trial*17+pairs)%256)-128;
            rows.cpu(x,ref.data());
            require(rows.run(x,out.data()),"unexpected CPU fallback");
            require(out==ref,"integer mismatch");
            for(int j=0;j<a+b;j++){
                float y=float(out[j])*rows.scale[j];
                require(std::isfinite(y) && y==float(ref[j])*rows.scale[j],"scaled output");
            }
        }
        if(!pairs){
            require(!rows.run(x,out.data(),true) && out==ref,"recovery");
            require(!rows.run(x,out.data()) && out==ref,"sticky fallback");
            rows=Rows{};
        }
        ++pairs;
        printf("verified %d %d %d %d\n",pairs,a,b,header[2]);
        fflush(stdout);
    }
    require(feof(stdin) && pairs>0,"missing inputs");
}
