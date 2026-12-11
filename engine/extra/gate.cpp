// SPDX-License-Identifier: AGPL-3.0-or-later
// Fixed 4x4 signed-byte dot tile. Weights and inputs each have four K-long rows.
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>

extern "C" void r05_gate_dot_four(const int8_t* input, const int8_t* weights,
                                  size_t k, int32_t* sums) {
    int32x4_t acc[4][4]{};
    for (size_t j=0; j<k; j+=16) {
        const int8x16_t w[4] = {vld1q_s8(weights+j), vld1q_s8(weights+k+j),
                                vld1q_s8(weights+2*k+j), vld1q_s8(weights+3*k+j)};
        for (size_t row=0; row<4; ++row) {
            const auto x=vld1q_s8(input+row*k+j);
            for (size_t col=0; col<4; ++col)
                acc[row][col]=vdotq_s32(acc[row][col],x,w[col]);
        }
    }
    for (size_t row=0; row<4; ++row)
        for (size_t col=0; col<4; ++col)
            sums[row*4+col]=vaddvq_s32(acc[row][col]);
}
