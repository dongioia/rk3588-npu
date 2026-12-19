// SPDX-License-Identifier: AGPL-3.0-only
// One resident graph. Change policy only between synchronized graph runs.
#include <arm_neon.h>
#include <stdatomic.h>
static int tb_enabled;
static atomic_int tb_seen;
__attribute__((visibility("default"))) int tb_mode(int on);
int tb_mode(int on) {
    tb_enabled = on;
    return atomic_exchange_explicit(&tb_seen, 0, memory_order_relaxed);
}

// One 64-weight block. Maintain the four independent dot lanes of the
// ARM oracle. Support all four Q2_0 codes, including the fourth code.
static inline int32x4_t tb_half(uint8x16_t a, uint8x16_t b, const int8_t *q) {
    const int8x16_t one = vdupq_n_s8(1);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(a), one);
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(b), one);
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q)), hi, vld1q_s8(q+16));
}
static inline __attribute__((always_inline)) void tb_rows(int n, int rows, float *s, size_t step, const block_q2_0 *w, const char *input, size_t stride) {
    if (!atomic_load_explicit(&tb_seen, memory_order_relaxed))
        atomic_store_explicit(&tb_seen,1,memory_order_relaxed);
    float32x4_t acc[4] = {0};
    const uint8x16_t mask = vdupq_n_u8(3);
    for (int i=0;i<n/64;i++) {
        const uint8x16_t v = vld1q_u8(w[i].qs);
        const uint8x16_t p = vandq_u8(v,mask);
        const uint8x16_t q = vandq_u8(vshrq_n_u8(v,2),mask);
        const uint8x16_t r = vandq_u8(vshrq_n_u8(v,4),mask);
        const uint8x16_t t = vshrq_n_u8(v,6);
        const uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(p,q));
        const uint16x8_t b = vreinterpretq_u16_u8(vzip1q_u8(r,t));
        const uint16x8_t c = vreinterpretq_u16_u8(vzip2q_u8(p,q));
        const uint16x8_t d = vreinterpretq_u16_u8(vzip2q_u8(r,t));
        const uint8x16_t v0=vreinterpretq_u8_u16(vzip1q_u16(a,b));
        const uint8x16_t v1=vreinterpretq_u8_u16(vzip2q_u16(a,b));
        const uint8x16_t v2=vreinterpretq_u8_u16(vzip1q_u16(c,d));
        const uint8x16_t v3=vreinterpretq_u8_u16(vzip2q_u16(c,d));
        const float scale = GGML_CPU_FP16_TO_FP32(w[i].d);
        for (int j=0;j<rows;j++){
            const block_q8_0 *x=(const block_q8_0 *)(input+j*stride)+2*i;
            const int32x4_t first=tb_half(v0,v1,x[0].qs);
            const int32x4_t last=tb_half(v2,v3,x[1].qs);
            acc[j]=vmlaq_n_f32(acc[j],vcvtq_f32_s32(first),scale*GGML_CPU_FP16_TO_FP32(x[0].d));
            acc[j]=vmlaq_n_f32(acc[j],vcvtq_f32_s32(last),scale*GGML_CPU_FP16_TO_FP32(x[1].d));
        }
    }
    for(int j=0;j<rows;j++)s[j*step]=vaddvq_f32(acc[j]);
}
static void tb_dot(int n, float *s, size_t bs, const void *vx, size_t bx,
                   const void *vy, size_t by, int nrc) {
    if (!tb_enabled) {
        ggml_vec_dot_q2_0_q8_0(n,s,bs,vx,bx,vy,by,nrc);
        return;
    }
    GGML_ASSERT(nrc==1 && n%64==0);
    tb_rows(n,1,s,0,vx,vy,0);
}
