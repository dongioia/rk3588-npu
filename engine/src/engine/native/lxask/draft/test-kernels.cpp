// SPDX-License-Identifier: MIT
// Compare the four-row Q4_K and Q6_K kernels with four calls of the one-row kernels, bit by bit, on random blocks.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using Kernel = void(int, float *, size_t, const void *, const void *, int, int);
extern "C" {
Kernel ggml_gemm_q4_K_8x4_q8_K, ggml_gemm_q6_K_8x4_q8_K, ggml_gemv_q4_K_8x4_q8_K, ggml_gemv_q6_K_8x4_q8_K;
void ggml_quantize_mat_q8_K_4x4(const float *, void *, int64_t);
void quantize_row_q8_K(const float *, void *, int64_t);
}
int main() {
    const int width = 1536, columns = 512, blocks = width / 256;
    int bad = 0;
    for (const bool six : {false, true}) {
        const size_t size = six ? 16 + 128 + 1024 + 512 : 16 + 16 + 96 + 1024;  // eight interleaved columns
        Kernel *four = six ? ggml_gemm_q6_K_8x4_q8_K : ggml_gemm_q4_K_8x4_q8_K, *one = six ? ggml_gemv_q6_K_8x4_q8_K : ggml_gemv_q4_K_8x4_q8_K;
        std::vector<uint8_t> weights(size * blocks * columns / 8), group(blocks * (16 + 1024 + 128)), single(blocks * (4 + 256 + 32));
        std::vector<float> x(4 * width), a(4 * columns), b(columns);
        int different = 0, all = 0;
        for (int round = 0; round < 40; round++) {
            for (auto &w : weights) w = rand() >> 7;
            for (size_t block = 0; block < weights.size(); block += size)
                for (int i = 0; i < (six ? 8 : 16); i++) {
                    const __fp16 scale = (rand() % 2000 - (six ? 1000 : 0)) * 1e-5f;
                    memcpy(&weights[block + 2 * i], &scale, 2);
                }
            for (auto &v : x) v = (rand() % 20001 - 10000) * (round % 3 ? 1e-3f : 1e-1f);
            if (round == 7) std::fill(x.begin(), x.begin() + 256, 0.f);
            ggml_quantize_mat_q8_K_4x4(x.data(), group.data(), width);
            four(width, a.data(), columns, weights.data(), group.data(), 4, columns);
            for (int row = 0; row < 4; row++) {
                quantize_row_q8_K(&x[row * width], single.data(), width);
                one(width, b.data(), columns, weights.data(), single.data(), 1, columns);
                for (int i = 0; i < columns; i++, all++) different += memcmp(&a[row * columns + i], &b[i], 4) != 0;
            }
        }
        printf("%s: %d of %d values differ from the one-row kernel\n", six ? "Q6_K" : "Q4_K", different, all);
        bad += different;
    }
    return bad != 0;
}
