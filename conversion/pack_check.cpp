// SPDX-License-Identifier: MIT
#include "rk_npu_i4_cpu.h"
extern "C" int check_pack(int k, int n, const int8_t* src, uint8_t* dst) {
    return rknpu2_matmul_open::detail::pack_i4_weights(k, n, 0, k, k, n, src, dst);
}
