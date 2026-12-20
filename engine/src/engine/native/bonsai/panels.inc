// SPDX-License-Identifier: AGPL-3.0-only
// One immutable model per benchmark process. One entry per contiguous 2-D weight.
#include <pthread.h>
#include <time.h>
static struct {
    const void *src;
    block_q2_0 *buf;
    size_t bytes;
} tb_bank[512];
static pthread_mutex_t tb_lock=PTHREAD_MUTEX_INITIALIZER;
static int tb_count;
static size_t tb_bytes;
static double tb_pack_ms;

static const block_q2_0 *tb_panels(const struct ggml_tensor *t) {
    const size_t bytes=ggml_nbytes(t);
    GGML_ASSERT(bytes%sizeof(block_q2_0)==0);
    GGML_ASSERT(!pthread_mutex_lock(&tb_lock));
    int id=0;
    while(id<tb_count && tb_bank[id].src!=t->data) ++id;
    if(id==tb_count) {
        struct timespec begin,end;
        GGML_ASSERT(id<512 && clock_gettime(CLOCK_MONOTONIC,&begin)==0);
        const block_q2_0 *src=(const block_q2_0 *)t->data;
        block_q2_0 *out=malloc(bytes);
        GGML_ASSERT(out);
        for(size_t i=0;i<bytes/sizeof(*src);++i){
            out[i].d=src[i].d;
            // Transpose 4 x 4 bytes, then transpose 4 x 4 two-bit fields per word.
            const uint8x16_t order={0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15};
            uint32x4_t u=vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(src[i].qs),order));
            uint32x4_t x=vandq_u32(veorq_u32(u,vshrq_n_u32(u,6)),vdupq_n_u32(0x00cc00cc));
            u=veorq_u32(veorq_u32(u,x),vshlq_n_u32(x,6));
            x=vandq_u32(veorq_u32(u,vshrq_n_u32(u,12)),vdupq_n_u32(0x0000f0f0));
            u=veorq_u32(veorq_u32(u,x),vshlq_n_u32(x,12));
            vst1q_u8(out[i].qs,vreinterpretq_u8_u32(u));
        }
        tb_bank[id].src=src;
        tb_bank[id].buf=out;
        tb_bank[id].bytes=bytes;
        tb_count++;
        tb_bytes+=bytes;
        GGML_ASSERT(clock_gettime(CLOCK_MONOTONIC,&end)==0);
        tb_pack_ms+=1000.0*(end.tv_sec-begin.tv_sec)+1e-6*(end.tv_nsec-begin.tv_nsec);
    }
    GGML_ASSERT(tb_bank[id].bytes==bytes);
    const block_q2_0 *p=tb_bank[id].buf;
    GGML_ASSERT(!pthread_mutex_unlock(&tb_lock));
    return p;
}
__attribute__((visibility("default"))) size_t tb_info(int *n,double *ms,int release);
size_t tb_info(int *n,double *ms,int release) {
    *n=tb_count; *ms=tb_pack_ms;
    size_t bytes=tb_bytes;
    if(release){
        for(int i=0;i<tb_count;++i)free(tb_bank[i].buf);
        tb_count=0;tb_bytes=0;tb_pack_ms=0;
    }
    return bytes;
}
