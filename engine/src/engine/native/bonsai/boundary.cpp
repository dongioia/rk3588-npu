// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for rejecting lossy partial-sum layouts before device testing.
#include "ggml-cpu.h"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

struct W { __fp16 d; uint8_t q[16]; };
struct X { __fp16 d; int8_t q[32]; };
static_assert(sizeof(W)==18 && sizeof(X)==34);
using Dots=std::array<int,16>;
struct Case {
    W w[64]{};
    X x[128]{};
    Case(){
        for(auto &b:w)std::memset(b.q,0x55,sizeof b.q);
    }
    void set(int k,int v){
        int shift=2*(k%4);
        auto &q=w[k/64].q[(k%64)/4];
        q=(q&~(3<<shift))|((v+1)<<shift);
    }
    Dots partials()const{
        Dots p{};
        for(int k=0;k<128;k++){
            int v=((w[k/64].q[(k%64)/4]>>(2*(k%4)))&3)-1;
            p[4*(k/32)+(k%16)/4]+=v*x[k/32].q[k%32];
        }
        return p;
    }
    void check(const char *name,float expected)const{
        auto p=partials();
        float a[4]{};
        for(int h=0;h<4;h++){
            float d=float(w[h/2].d)*float(x[h].d);
            for(int j=0;j<4;j++)a[j]+=d*p[4*h+j];
            std::printf("%s %d",name,h);
            for(float f:a)std::printf(" %a",double(f));
            std::puts("");
        }
        float y=(a[0]+a[1])+(a[2]+a[3]),ref=0;
        auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q2_0)->vec_dot;
        dot(4096,&ref,0,w,0,x,0,1);
        if(std::memcmp(&y,&ref,4)||std::memcmp(&ref,&expected,4))std::abort();
        std::printf("exact %s %a\n",name,double(ref));
    }
};
int main(){
    ggml_cpu_init();
    Case s;
    s.w[0].d=1;
    s.x[0].d=1;
    s.x[1].d=2;
    s.x[0].q[0]=s.x[1].q[0]=127;
    Case t=s;
    s.set(0,1);
    t.set(32,1);
    s.check("first",127);
    t.check("second",254);
    Case a;
    a.w[0].d=a.w[1].d=512;
    a.x[0].d=a.x[2].d=32768;
    a.x[1].d=1.0f/512;
    a.x[0].q[0]=a.x[1].q[0]=a.x[1].q[4]=a.x[2].q[0]=1;
    a.set(0,1);
    a.set(64,-1);
    Case b=a;
    a.set(32,1);
    b.set(36,1);
    a.check("tie",0);
    b.check("separate",1);
    Case e;
    e.w[0].d=1;
    e.x[0].d=1;
    for(int k=0;k<32;k++){
        e.x[0].q[k]=k%2?127:-128;
        e.set(k,2);
    }
    e.check("extremes",-32);
}
