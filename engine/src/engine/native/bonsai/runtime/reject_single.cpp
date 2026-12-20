// SPDX-License-Identifier: AGPL-3.0-only
// Test plugin only. Corrupt the first FFN prefix after the real fence and
// report failure. The recovered logits must still match the stock oracle.
#include <dlfcn.h>
#include <cstdlib>

extern "C" int bonsai_submit(int group,int rows,const void *w,const void *x,float *out) {
    static void *lib=dlopen(std::getenv("BONSAI_TEST_PLUGIN"),RTLD_NOW|RTLD_LOCAL);
    static auto real=lib?reinterpret_cast<decltype(&bonsai_submit)>(
        dlsym(lib,"bonsai_submit")):nullptr;
    if (!real || !real(group,rows,w,x,out)) return 0;
    if (rows==1 && (group==0 || group==5 || group==6) && out) {
        out[0]=1e30f;
        return 0;
    }
    return 1;
}
