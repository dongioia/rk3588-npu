// SPDX-License-Identifier: MIT
// Four-row Q4_K and Q6_K kernels for the Cortex-A76, for llama.cpp's ggml-cpu/arch/arm/repack.cpp (MIT, the ggml authors).
// patch-llama.py appends this file there. The results have the same bits as four calls of the one-row kernels.
// GCC 16 unrolls the intrinsic loops into long dependent SDOT chains and spills most registers,
// so the inner loops are written out: every accumulator stays in a register and is used once per pass.
#define ROWS4(A0, A1, A2, A3, Q, X) \
    "sdot " A0 ".4s, " Q ".16b, " X ".4b[0]\n sdot " A1 ".4s, " Q ".16b, " X ".4b[1]\n" \
    "sdot " A2 ".4s, " Q ".16b, " X ".4b[2]\n sdot " A3 ".4s, " Q ".16b, " X ".4b[3]\n"
#define ZERO16 \
    "movi v0.4s,#0\n movi v1.4s,#0\n movi v2.4s,#0\n movi v3.4s,#0\n movi v4.4s,#0\n movi v5.4s,#0\n movi v6.4s,#0\n movi v7.4s,#0\n" \
    "movi v8.4s,#0\n movi v9.4s,#0\n movi v10.4s,#0\n movi v11.4s,#0\n movi v12.4s,#0\n movi v13.4s,#0\n movi v14.4s,#0\n movi v15.4s,#0\n"
#define STORE16 \
    "stp q0,q1,[%[acc]]\n stp q2,q3,[%[acc],#32]\n stp q4,q5,[%[acc],#64]\n stp q6,q7,[%[acc],#96]\n" \
    "stp q8,q9,[%[acc],#128]\n stp q10,q11,[%[acc],#160]\n stp q12,q13,[%[acc],#192]\n stp q14,q15,[%[acc],#224]\n"
#define VREGS "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"

// acc: low values [0..3] rows 0..3 columns 0-3, [4..7] columns 4-7; [8..15] the same for the high values
// All four 64-value groups of a block. The accumulators start from the bits of 1.5 * 2^23 and are never cleared: they are
// stored after each group, and the float difference of two stores is the exact sum of that group (it stays far below 2^22).
// SCVTF and the 32-bit MLA take two cycles each on this core, FSUB and FMLA half a cycle.
static inline void a76_q4_dots(const uint8_t * q4, const int8_t * q8, float32x4_t * acc) {
    const int8_t * q8h = q8 + 128;
    long n, m = 4;
    __asm__ __volatile__("movi v0.4s,#0x4b,lsl #24\n orr v0.4s,#0x40,lsl #16\n"
        "mov v1.16b,v0.16b\n mov v2.16b,v0.16b\n mov v3.16b,v0.16b\n mov v4.16b,v0.16b\n mov v5.16b,v0.16b\n mov v6.16b,v0.16b\n mov v7.16b,v0.16b\n mov v8.16b,v0.16b\n"
        "mov v9.16b,v0.16b\n mov v10.16b,v0.16b\n mov v11.16b,v0.16b\n mov v12.16b,v0.16b\n mov v13.16b,v0.16b\n mov v14.16b,v0.16b\n mov v15.16b,v0.16b\n movi v31.16b,#15\n"
        "2: mov %[n],#8\n"
        "1:\n"
        "ldp q18,q19,[%[q4]],#32\n ldr q16,[%[q8]],#16\n ldr q17,[%[q8h]],#16\n"
        "and v20.16b,v18.16b,v31.16b\n ushr v21.16b,v18.16b,#4\n"
        ROWS4("v0", "v1", "v2", "v3", "v20", "v16")
        "and v22.16b,v19.16b,v31.16b\n ushr v23.16b,v19.16b,#4\n"
        ROWS4("v8", "v9", "v10", "v11", "v21", "v17")
        "subs %[n],%[n],#1\n"
        ROWS4("v4", "v5", "v6", "v7", "v22", "v16") ROWS4("v12", "v13", "v14", "v15", "v23", "v17")
        "b.ne 1b\n"
        "subs %[m],%[m],#1\n add %[q8],%[q8],#128\n add %[q8h],%[q8h],#128\n"
        "stp q0,q1,[%[acc]],#32\n stp q2,q3,[%[acc]],#32\n stp q4,q5,[%[acc]],#32\n stp q6,q7,[%[acc]],#32\n"
        "stp q8,q9,[%[acc]],#32\n stp q10,q11,[%[acc]],#32\n stp q12,q13,[%[acc]],#32\n stp q14,q15,[%[acc]],#32\n"
        "b.ne 2b\n"
        : [q4] "+r"(q4), [q8] "+r"(q8), [q8h] "+r"(q8h), [n] "=&r"(n), [m] "+r"(m), [acc] "+r"(acc) : : "cc", "memory", VREGS);
}

#define Q6_LOOP(SHIFT) \
    ZERO16 "movi v31.16b,#15\n movi v30.16b,#3\n movi v29.16b,#48\n movi v28.16b,#32\n" \
    "1:\n" \
    "ldp q18,q19,[%[ql]],#32\n ldp q20,q21,[%[qh]],#32\n ldr q16,[%[q8]],#16\n ldr q17,[%[q8h]],#16\n" \
    "prfm pldl1keep,[%[ql],#512]\n" \
    "subs %[n],%[n],#1\n" SHIFT \
    "and v22.16b,v18.16b,v31.16b\n and v24.16b,v20.16b,v30.16b\n ushr v23.16b,v18.16b,#4\n and v25.16b,v20.16b,v29.16b\n" \
    "sli v22.16b,v24.16b,#4\n orr v23.16b,v23.16b,v25.16b\n sub v22.16b,v22.16b,v28.16b\n sub v23.16b,v23.16b,v28.16b\n" \
    "and v24.16b,v19.16b,v31.16b\n and v26.16b,v21.16b,v30.16b\n ushr v25.16b,v19.16b,#4\n and v27.16b,v21.16b,v29.16b\n" \
    "sli v24.16b,v26.16b,#4\n orr v25.16b,v25.16b,v27.16b\n sub v24.16b,v24.16b,v28.16b\n sub v25.16b,v25.16b,v28.16b\n" \
    ROWS4("v0", "v1", "v2", "v3", "v22", "v16") ROWS4("v8", "v9", "v10", "v11", "v23", "v17") \
    ROWS4("v4", "v5", "v6", "v7", "v24", "v16") ROWS4("v12", "v13", "v14", "v15", "v25", "v17") \
    "b.ne 1b\n" STORE16

static inline void a76_q6_dots(const uint8_t * ql, const uint8_t * qh, const int8_t * q8, bool upper, int32x4_t * acc) {
    const int8_t * q8h = q8 + 256;
    long n = 4;
    if (upper) {
        __asm__ __volatile__(Q6_LOOP("ushr v20.16b,v20.16b,#2\n ushr v21.16b,v21.16b,#2\n")
            : [ql] "+r"(ql), [qh] "+r"(qh), [q8] "+r"(q8), [q8h] "+r"(q8h), [n] "+r"(n) : [acc] "r"(acc) : "cc", "memory", VREGS);
    } else {
        __asm__ __volatile__(Q6_LOOP("")
            : [ql] "+r"(ql), [qh] "+r"(qh), [q8] "+r"(q8), [q8h] "+r"(q8h), [n] "+r"(n) : [acc] "r"(acc) : "cc", "memory", VREGS);
    }
}

// The eight 12-byte groups of 6-bit scales and mins of one block, all at once.
// scale[g][i]: column group g, 32-value group i, as exact floats. mins[g][h]: lane c holds groups 4h..4h+3 of column c.
static inline void a76_q4_scales(const uint8_t * in, float32x4_t scale[2][8], int8x16_t mins[2][2]) {
    const uint8x16_t m6 = vdupq_n_u8(0x3f), m4 = vdupq_n_u8(0x0f), m2 = vdupq_n_u8(0x30);
    const uint8x16_t bits = vreinterpretq_u8_u32(vdupq_n_u32(0x4b400000));
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    static const uint8_t pick[4][16] = { { 0,17,18,19, 1,17,18,19, 2,17,18,19, 3,17,18,19 }, { 4,17,18,19, 5,17,18,19, 6,17,18,19, 7,17,18,19 },
                                         { 8,17,18,19, 9,17,18,19, 10,17,18,19, 11,17,18,19 }, { 12,17,18,19, 13,17,18,19, 14,17,18,19, 15,17,18,19 } };
    const uint8x16_t p[4] = { vld1q_u8(pick[0]), vld1q_u8(pick[1]), vld1q_u8(pick[2]), vld1q_u8(pick[3]) };
    static const uint8_t turned[16] = { 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15 };
    const uint8x16_t turn = vld1q_u8(turned);
    for (int h = 0; h < 2; h++) {
        const uint32x4x3_t w = vld3q_u32((const uint32_t *) (in + 48 * h));
        const uint8x16_t w0 = vreinterpretq_u8_u32(w.val[0]), w1 = vreinterpretq_u8_u32(w.val[1]), w2 = vreinterpretq_u8_u32(w.val[2]);
        const uint8x16_t s[2] = { vandq_u8(w0, m6), vorrq_u8(vandq_u8(w2, m4), vandq_u8(vshrq_n_u8(w0, 2), m2)) };
        const uint8x16_t m[2] = { vandq_u8(w1, m6), vorrq_u8(vshrq_n_u8(w2, 4), vandq_u8(vshrq_n_u8(w1, 2), m2)) };
        for (int g = 0; g < 2; g++) {
            const uint8x16x2_t t = { { s[g], bits } };
            for (int i = 0; i < 4; i++) scale[g][4 * h + i] = vsubq_f32(vreinterpretq_f32_u8(vqtbl2q_u8(t, p[i])), magic);
            mins[g][h] = vreinterpretq_s8_u8(vqtbl1q_u8(m[g], turn));
        }
    }
}

void ggml_gemm_q4_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    assert(n % QK_K == 0 && nr % 4 == 0 && nc % 8 == 0);
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * GGML_RESTRICT q8 = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_Kx8 * GGML_RESTRICT q4 = (const block_q4_Kx8 *) vx + x * nb;
            float32x4_t sum[2][4];  // column group, row
            for (auto & g : sum) for (auto & v : g) v = vdupq_n_f32(0);
            for (int b = 0; b < nb; b++) {
                float32x4_t acc[4][16], sc[2][8];
                int8x16_t mn[2][2];
                a76_q4_scales(q4[b].scales, sc, mn);
                a76_q4_dots(q4[b].qs, q8[b].qs, acc[0]);
                // Sums of 32 activations, regrouped as four per row and split into 128 * high + low so that SDOT can take them.
                int16x8_t two[4];
                for (int sb = 0; sb < 4; sb++) two[sb] = vpaddq_s16(vld1q_s16(q8[b].bsums + 16 * sb), vld1q_s16(q8[b].bsums + 16 * sb + 8));
                int8x16_t xh[2], xl[2];  // 32-value groups 0..3 and 4..7, one lane per row
                for (int h = 0; h < 2; h++) {
                    const int16x8_t r01 = vreinterpretq_s16_s32(vzip1q_s32(vreinterpretq_s32_s16(two[2 * h]), vreinterpretq_s32_s16(two[2 * h + 1])));
                    const int16x8_t r23 = vreinterpretq_s16_s32(vzip2q_s32(vreinterpretq_s32_s16(two[2 * h]), vreinterpretq_s32_s16(two[2 * h + 1])));
                    xh[h] = vshrn_high_n_s16(vshrn_n_s16(r01, 7), r23, 7);
                    xl[h] = vandq_s8(vuzp1q_s8(vreinterpretq_s8_s16(r01), vreinterpretq_s8_s16(r23)), vdupq_n_s8(127));
                }
                const float32x4_t xd = vld1q_f32(q8[b].d);
                for (int g = 0; g < 2; g++) {
                    const float32x4_t d = vcvt_f32_f16(vld1_f16((const __fp16 *) q4[b].d + 4 * g)), dm = vcvt_f32_f16(vld1_f16((const __fp16 *) q4[b].dmin + 4 * g));
                    #define A76_ROW(R) { \
                        const float32x4_t f = vmulq_laneq_f32(d, xd, R); \
                        float32x4_t t = sum[g][R]; \
                        /* low * scale + high * scale stays below 2^24, so the float value is the exact integer */ \
                        float32x4_t pl = magic, ph = magic; \
                        for (int sb = 0; sb < 4; sb++) { \
                            const float32x4_t l = acc[sb][g * 4 + R], h = acc[sb][8 + g * 4 + R]; \
                            t = vfmaq_f32(t, f, vfmaq_f32(vmulq_f32(vsubq_f32(l, pl), sc[g][2 * sb]), vsubq_f32(h, ph), sc[g][2 * sb + 1])); \
                            pl = l; ph = h; \
                        } \
                        int32x4_t bias = vdotq_laneq_s32(vdotq_laneq_s32(vdupq_n_s32(0), mn[g][0], xh[0], R), mn[g][1], xh[1], R); \
                        bias = vaddq_s32(vshlq_n_s32(bias, 7), vdupq_n_s32(0x4b400000));  /* at most 8 * 63 * 32 * 127, below 2^22 */ \
                        bias = vdotq_laneq_s32(vdotq_laneq_s32(bias, mn[g][0], xl[0], R), mn[g][1], xl[1], R); \
                        /* separate product and difference, like the one-row kernel */ \
                        float32x4_t p = vmulq_f32(vsubq_f32(vreinterpretq_f32_s32(bias), magic), vmulq_laneq_f32(dm, xd, R)); \
                        __asm__("" : "+w"(p)); \
                        sum[g][R] = vsubq_f32(t, p); }
                    A76_ROW(0) A76_ROW(1) A76_ROW(2) A76_ROW(3)
                    #undef A76_ROW
                }
            }
            for (int r = 0; r < 4; r++) for (int g = 0; g < 2; g++) vst1q_f32(s + (y * 4 + r) * bs + x * 8 + 4 * g, sum[g][r]);
        }
    }
}

void ggml_gemm_q6_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    assert(n % QK_K == 0 && nr % 4 == 0 && nc % 8 == 0);
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * GGML_RESTRICT q8 = (const block_q8_Kx4 *) vy + y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_q6_Kx8 * GGML_RESTRICT q6 = (const block_q6_Kx8 *) vx + x * nb;
            float32x4_t sum[8];
            for (auto & v : sum) v = vdupq_n_f32(0);
            for (int b = 0; b < nb; b++) {
                const float32x4_t d[2] = { vcvt_f32_f16(vld1_f16((const __fp16 *) q6[b].d)), vcvt_f32_f16(vld1_f16((const __fp16 *) q6[b].d + 4)) };
                int32x4_t tot[8];
                for (auto & v : tot) v = vdupq_n_s32(0);
                for (int half = 0; half < 2; half++) {
                    for (int sb = 0; sb < 4; sb++) {
                        int32x4_t acc[16];
                        a76_q6_dots(q6[b].ql + half * 512 + sb * 128, q6[b].qh + half * 256 + ((sb * 128) & 255), q8[b].qs + half * 512 + sb * 64, sb > 1, acc);
                        const int16x8_t l = vmovl_s8(vld1_s8(q6[b].scales + (half * 8 + sb) * 8)), h = vmovl_s8(vld1_s8(q6[b].scales + (half * 8 + sb + 4) * 8));
                        const int32x4_t lo[2] = { vmovl_s16(vget_low_s16(l)), vmovl_high_s16(l) }, hi[2] = { vmovl_s16(vget_low_s16(h)), vmovl_high_s16(h) };
                        for (int r = 0; r < 4; r++) {
                            for (int g = 0; g < 2; g++) {
                                tot[r * 2 + g] = vmlaq_s32(vmlaq_s32(tot[r * 2 + g], acc[g * 4 + r], lo[g]), acc[8 + g * 4 + r], hi[g]);
                            }
                        }
                    }
                }
                for (int r = 0; r < 4; r++) {
                    for (int g = 0; g < 2; g++) {
                        // fused, like the one-row kernel, so a token gets the same bits alone or in a batch
                        sum[r * 2 + g] = vfmaq_f32(sum[r * 2 + g], vcvtq_f32_s32(tot[r * 2 + g]), vmulq_n_f32(d[g], q8[b].d[r]));
                    }
                }
            }
            for (int r = 0; r < 4; r++) {
                vst1q_f32(s + (y * 4 + r) * bs + x * 8, sum[r * 2]);
                vst1q_f32(s + (y * 4 + r) * bs + x * 8 + 4, sum[r * 2 + 1]);
            }
        }
    }
}
