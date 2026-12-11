#include "rk_npu_w4a8_cpu.h"
#include "rk_npu_half_bits.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rknpu2_matmul_open::detail {
namespace {
inline float value(float x) {
    return x;
}
inline float value(uint16_t x) {
    return rknpu2_matmul_open::bits::half_to_float(x);
}
#if defined(__aarch64__)
inline float32x4_t load4(const float *p) {
    return vld1q_f32(p);
}
inline float32x4_t load4(const uint16_t *p) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
#else
    const float v[4] = {value(p[0]), value(p[1]), value(p[2]), value(p[3])};
    return vld1q_f32(v);
#endif
}
template <class T> int8x16_t quant16(const T *p, float inv) {
    const auto scale = vdupq_n_f32(inv);
    const auto lo = vdupq_n_s32(-127), hi = vdupq_n_s32(127);
    // Keep all four groups in SIMD registers. GCC -O2 otherwise emits a
    // counted loop that spills the int32x4_t array to the stack for every 16 A.
    const auto quant4 = [&](const T* q) {
        return vqmovn_s32(vmaxq_s32(lo, vminq_s32(hi,
            vcvtaq_s32_f32(vmulq_f32(load4(q), scale)))));
    };
    const auto q0 = quant4(p), q1 = quant4(p + 4);
    const auto q2 = quant4(p + 8), q3 = quant4(p + 12);
    return vcombine_s8(vqmovn_s16(vcombine_s16(q0, q1)),
                       vqmovn_s16(vcombine_s16(q2, q3)));
}
void pack16(uint8x16_t nibbles, uint8_t *dst) {
    const auto even = vget_low_u8(vuzp1q_u8(nibbles, nibbles));
    const auto odd = vget_low_u8(vuzp2q_u8(nibbles, nibbles));
    vst1_u8(dst, vorr_u8(vshl_n_u8(even, 4), odd));
}
#endif

template <class T>
int scales_impl(const T *A, int M, int K, int threads, float *scales, float *inverse) {
    int bad = 0;
#pragma omp parallel for num_threads(threads)                                                      \
    reduction(| : bad) if (threads > 1 && int64_t(M) * K >= 8192)
    for (int m = 0; m < M; ++m) {
        const T *row = A + size_t(m) * K;
        float maximum = 0;
        int k = 0;
#if defined(__aarch64__)
        auto vmax = vdupq_n_f32(0);
        auto invalid = vdupq_n_u32(0);
        for (; k + 4 <= K; k += 4) {
            const auto x = load4(row + k);
            const auto bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fffffff));
            invalid = vorrq_u32(invalid, vcgeq_u32(bits, vdupq_n_u32(0x7f800000)));
            vmax = vmaxq_f32(vmax, vabsq_f32(x));
        }
        if (vmaxvq_u32(invalid))
            bad = 1;
        maximum = vmaxvq_f32(vmax);
#endif
        for (; k < K; ++k) {
            const float x = value(row[k]);
            if (!std::isfinite(x))
                bad = 1;
            maximum = std::max(maximum, std::fabs(x));
        }
        const float s = maximum == 0 ? 1.0f : std::max(maximum / 127.0f, FLT_MIN);
        scales[m] = s;
        inverse[m] = 1.0f / s;
    }
    return bad ? RK_NPU_ERR_PARAM : RK_NPU_OK;
}

template <class T> int pack_impl(const W4A8Input &input, const rk_npu_i4_input_tile &t) {
    const auto *A = static_cast<const T *>(input.A);
    // Four tokens per block keep source rows local while writing complete
    // 128-byte native blocks. Workers never share destination cache lines.
    // The executor has already zeroed the buffer; the standalone helper also
    // defines padding, without clearing the full buffer a second time.
    const int blocks = (t.rows + 7) / 8;
#pragma omp parallel for num_threads(input.threads) schedule(static) \
    if(input.threads > 1 && blocks > 1 && int64_t(t.rows) * t.padded_k >= 8192)
    for (int block = 0; block < blocks; ++block) {
      const int r0 = block * 8, rend = std::min(r0 + 8, t.rows);
      for (int kb = 0; kb < t.padded_k; kb += 32) {
        const int valid = std::min(32, std::max(0, t.k - kb));
        for (int r = r0; r < rend; r += 2) {
            const int m = (t.m0 + r) / 2;
            const T *src = A + size_t(m) * input.K + t.k0 + kb;
            auto *high = input.layout == I4InputLayout::Panel8 && t.rows >= 8
                ? t.dst + size_t(r / 8) * 4 * t.padded_k + (size_t(kb / 32) * 8 + r % 8) * 16
                : t.dst + (size_t(kb / 32) * t.rows + r) * 16;
            auto *low = high + 16;
            if (valid != 32) {
                std::memset(high, 0, 16);
                std::memset(low, 0, 16);
            }
            int j = 0;
#if defined(__aarch64__)
            for (; j + 16 <= valid; j += 16) {
                const auto q = vreinterpretq_u8_s8(quant16(src + j, input.inverse[m]));
                pack16(vshrq_n_u8(q, 4), high + j / 2);
                pack16(veorq_u8(vandq_u8(q, vdupq_n_u8(15)), vdupq_n_u8(8)), low + j / 2);
            }
#endif
            for (; j < valid; ++j) {
                const int code = int(std::max(
                    -127.0f, std::min(127.0f, std::round(value(src[j]) * input.inverse[m]))));
                const uint8_t q = uint8_t(code), h = q >> 4, l = (q & 15) ^ 8;
                if (j & 1) {
                    high[j / 2] |= h;
                    low[j / 2] |= l;
                } else {
                    high[j / 2] = h << 4;
                    low[j / 2] = l << 4;
                }
            }
        }
      }
    }
    return RK_NPU_OK;
}
} // namespace

int w4a8_scales(const void *A, bool half, int M, int K, int threads, float *scales,
                float *inverse) {
    if (!A || M < 1 || K < 1 || threads < 1 || threads > 4 || !scales || !inverse)
        return RK_NPU_ERR_PARAM;
    return half ? scales_impl(static_cast<const uint16_t *>(A), M, K, threads, scales, inverse)
                : scales_impl(static_cast<const float *>(A), M, K, threads, scales, inverse);
}
int w4a8_finish_scales(int M, int threads, const uint32_t *maxima, int stride,
                       float *scales, float *inverse) {
    for (int m = 0; m < M; ++m) {
        uint32_t bits = 0;
        for (int t = 0; t < threads; ++t)
            bits = std::max(bits, maxima[size_t(t) * stride + m]);
        // Unsigned magnitude maxima retain nonfinite values as well as the
        // exact finite FP32 maximum. Reject them before the Down submission.
        if (bits >= 0x7f800000u) return RK_NPU_ERR_PARAM;
        float maximum;
        std::memcpy(&maximum, &bits, sizeof(maximum));
        const float scale = maximum == 0 ? 1.f : std::max(maximum / 127.f, FLT_MIN);
        scales[m] = scale;
        inverse[m] = 1.f / scale;
    }
    return RK_NPU_OK;
}
int w4a8_pack(void *user, const rk_npu_i4_input_tile *t) {
    if (!user || !t)
        return RK_NPU_ERR_PARAM;
    const auto &input = *static_cast<const W4A8Input *>(user);
    if ((input.layout != I4InputLayout::Native && input.layout != I4InputLayout::Panel8) ||
        (input.layout == I4InputLayout::Panel8 && t->rows >= 8 && t->rows % 8) || !input.A || !input.scales || !input.inverse || !t->dst || t->m0 < 0 || t->m0 % 2 ||
        t->rows < 2 || t->rows > (input.layout == I4InputLayout::Panel8 ? 512 : 128) || t->rows % 2 ||
        int64_t(t->m0) + t->rows > int64_t(input.M) * 2 || t->k0 < 0 || t->k < 1 ||
        int64_t(t->k0) + t->k > input.K || t->padded_k < t->k || t->padded_k > I4_K_TILE_MAX ||
        t->padded_k % 32 || t->bytes < uint64_t(t->rows) * t->padded_k / 2 ||
        input.threads < 1 || input.threads > 4)
        return RK_NPU_ERR_PARAM;
    return input.half ? pack_impl<uint16_t>(input, *t) : pack_impl<float>(input, *t);
}

// Grouped packing of every M panel of one wave in a single OpenMP region.
// The known W4 producer defines every byte of every panel, padding
// included, so I4Plan::pack can skip the per-tile clear and open one team
// for the whole wave instead of one per panel. The byte calculation is the
// stock pack_impl body, unchanged; only the work partition differs (all
// (panel, 8-row block) items of the wave share one region). Other
// producers keep the original per-tile path in I4Plan::pack.
// Integration note: the declaration belongs in rk_npu_w4a8_cpu.h next to
// w4a8_pack; it is repeated file-locally in rk_npu_i4_plan.cpp because
// only the two .cpp files are in scope for this step.
namespace {
template <class T>
void pack_panel_block(const W4A8Input &input, uint8_t *dst, int m0, int rows,
                      int k0, int k, int padded_k, int r0) {
  const auto *A = static_cast<const T *>(input.A);
  const int rend = std::min(r0 + 8, rows);
  for (int kb = 0; kb < padded_k; kb += 32) {
    const int valid = std::min(32, std::max(0, k - kb));
    for (int r = r0; r < rend; r += 2) {
      const int m = (m0 + r) / 2;
      const T *src = A + size_t(m) * input.K + k0 + kb;
      auto *high = input.layout == I4InputLayout::Panel8 && rows >= 8
          ? dst + size_t(r / 8) * 4 * padded_k + (size_t(kb / 32) * 8 + r % 8) * 16
          : dst + (size_t(kb / 32) * rows + r) * 16;
      auto *low = high + 16;
      if (valid != 32) {
        std::memset(high, 0, 16);
        std::memset(low, 0, 16);
      }
      int j = 0;
#if defined(__aarch64__)
      for (; j + 16 <= valid; j += 16) {
        const auto q = vreinterpretq_u8_s8(quant16(src + j, input.inverse[m]));
        pack16(vshrq_n_u8(q, 4), high + j / 2);
        pack16(veorq_u8(vandq_u8(q, vdupq_n_u8(15)), vdupq_n_u8(8)), low + j / 2);
      }
#endif
      for (; j < valid; ++j) {
        const int code = int(std::max(
            -127.0f, std::min(127.0f, std::round(value(src[j]) * input.inverse[m]))));
        const uint8_t q = uint8_t(code), h = q >> 4, l = (q & 15) ^ 8;
        if (j & 1) {
          high[j / 2] |= h;
          low[j / 2] |= l;
        } else {
          high[j / 2] = h << 4;
          low[j / 2] = l << 4;
        }
      }
    }
  }
}
} // namespace

int w4a8_pack_wave(const void *user, uint8_t *dst, int M, int m_tile,
                   int k0, int k, int padded_k, I4InputLayout layout) {
  if (!user || !dst || M < 1 || m_tile < 1 || k0 < 0 || k < 1 ||
      padded_k < k || padded_k > I4_K_TILE_MAX || padded_k % 32)
    return RK_NPU_ERR_PARAM;
  const auto &input = *static_cast<const W4A8Input *>(user);
  if (!input.A || !input.scales || !input.inverse ||
      (input.layout != I4InputLayout::Native && input.layout != I4InputLayout::Panel8) ||
      input.layout != layout || int64_t(k0) + k > input.K ||
      input.threads < 1 || input.threads > 4)
    return RK_NPU_ERR_PARAM;
  // Enumerate panels exactly like I4Plan::pack and apply the stock
  // w4a8_pack checks per panel. The first invalid panel aborts the whole
  // wave: stock would have packed the preceding panels first, but an
  // errored wave is discarded by the caller either way.
  struct Item { uint8_t *dst; int m0, rows, r0; };
  std::vector<Item> items;
  for (int m0 = 0; m0 < M; ) {
    const int rows = i4_m_rows(M - m0, m_tile, layout);
    if (rows < 2 || rows % 2 || m0 % 2 ||
        rows > (layout == I4InputLayout::Panel8 ? 512 : 128) ||
        int64_t(m0) + rows > int64_t(input.M) * 2 ||
        (layout == I4InputLayout::Panel8 && rows >= 8 && rows % 8))
      return RK_NPU_ERR_PARAM;
    uint8_t *panel = dst + uint64_t(m0) * padded_k / 2;
    for (int r0 = 0; r0 < rows; r0 += 8)
      items.push_back({panel, m0, rows, r0});
    m0 += rows;
  }
  const long long count = static_cast<long long>(items.size());
#pragma omp parallel for num_threads(input.threads) schedule(static) \
    if(input.threads > 1 && count > 1 && int64_t(M) * padded_k >= 8192)
  for (long long i = 0; i < count; ++i) {
    const Item &it = items[size_t(i)];
    if (input.half)
      pack_panel_block<uint16_t>(input, it.dst, it.m0, it.rows, k0, k, padded_k, it.r0);
    else
      pack_panel_block<float>(input, it.dst, it.m0, it.rows, k0, k, padded_k, it.r0);
  }
  return RK_NPU_OK;
}
} // namespace rknpu2_matmul_open::detail
