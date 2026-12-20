// SPDX-License-Identifier: AGPL-3.0-only
// Test plugin only. No raw activation or weight data leaves the process.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>

struct Counts {
    long long n, launch, suffix, finish, same_input;
};
static Counts counts[6];
static long long mark;
static int previous=-1;
static unsigned char qkv_input[128*34];

static long long now() {
    timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) std::abort();
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

static void flush() {
    if (!counts[1].n) return;
    FILE *f=std::fopen("intervals.txt","a");
    if (!f) std::abort();
    for (int i=0;i<6;i++) {
        auto &c=counts[i];
        if (c.n) std::fprintf(f,"%d %lld %lld %lld %lld %lld\n",
            i,c.n,c.launch,c.suffix,c.finish,c.same_input);
        c={};
    }
    if (std::fclose(f)) std::abort();
    previous=-1;
}

extern "C" int bonsai_submit(int group,int rows,const void *w,const void *x,float *out) {
    static void *lib=dlopen(std::getenv("BONSAI_TEST_PLUGIN"),RTLD_NOW|RTLD_LOCAL);
    static auto real=lib?reinterpret_cast<decltype(&bonsai_submit)>(
        dlsym(lib,"bonsai_submit")):nullptr;
    static const int registered=std::atexit(flush);
    if (!real || registered || group<0 || group>=6) return 0;
    if (rows!=1) {
        flush();
        return real(group,rows,w,x,out);
    }
    auto &c=counts[group];
    if (!out) {
        if (group==2) std::memcpy(qkv_input,x,sizeof(qkv_input));
        if (group==3 && previous==2 && !std::memcmp(qkv_input,x,sizeof(qkv_input)))
            ++c.same_input;
        previous=group;
    }
    auto begin=now();
    if (!real(group,rows,w,x,out)) return 0;
    auto end=now();
    if (!out) {
        c.launch+=end-begin;
        mark=end;
    } else {
        c.suffix+=begin-mark;
        c.finish+=end-begin;
        ++c.n;
    }
    return 1;
}
