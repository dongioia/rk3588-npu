#include "rk_npu_trace.h"
#include "rk_npu_kn_plan.h"
#include "rk_npu_cpu_kernels.h"
#include "rk_npu_dcomp.h"
#if __has_include("s02_linear.hpp")
#include "s02_linear.hpp"
#include <cstdio>
#endif

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace rknpu2_matmul_open::detail {

namespace {

rk_npu_matmul_i8_config make_wave_config(const I8KnPlanConfig& cfg, int kt) {
    rk_npu_matmul_i8_config mm{};
    rk_npu_matmul_i8_config_init(&mm, cfg.M, cfg.N, kt);
    mm.out_dtype = RK_NPU_I8_OUT_INT32;
    mm.a_layout = cfg.a_layout;
    mm.c_layout = cfg.c_layout;
    return mm;
}

rk_npu_matmul_i8_config make_weight_wave_config(int N, int kt) {
    rk_npu_matmul_i8_config mm{};
    rk_npu_matmul_i8_config_init(&mm, 1, N, kt);
    mm.out_dtype = RK_NPU_I8_OUT_INT32;
    mm.a_layout = RK_NPU_I8_A_LAYOUT_NORMAL;
    mm.c_layout = RK_NPU_I8_C_LAYOUT_NATIVE_N4_M4;
    return mm;
}

void make_b_slice(int N, int k0, int kt, const int8_t* B,
                  std::vector<int8_t>& slice) {
    slice.resize((size_t)kt * N);
    for (int k = 0; k < kt; ++k) {
        std::memcpy(slice.data() + (size_t)k * N,
                    B + (size_t)(k0 + k) * N, (size_t)N);
    }
}

} /* namespace */

int query_i8_kn_memory(const I8KnPlanConfig& config, I8KnMemoryInfo* out) {
    if (!out || config.M <= 0 || config.N <= 0 || config.K <= 0 ||
        config.k_tile <= 0 || config.k_tile > config.K || config.n_tile <= 0 ||
        config.npu_core_mask == 0 || (config.npu_core_mask & ~7u) != 0 ||
        config.npu_core_mask == 5u || config.npu_core_mask == 6u ||
        config.timeout_ms == 0)
        return RK_NPU_ERR_PARAM;
    // No signed INT32 overflow even for -128 * -128 in every term.
    if ((config.npu_reduce && (config.M > 128 || config.K > 131071)) ||
        (config.npu_dequant && !config.npu_reduce)) return RK_NPU_ERR_PARAM;

    const int align_n = std::max(MIN_CHANNEL_TILE,
                                 align_up(config.N, MIN_CHANNEL_TILE));
    const int n_tile = std::min(align_n,
                                align_up(config.n_tile, MIN_CHANNEL_TILE));
    if (ceil_div(align_n, n_tile) < __builtin_popcount(config.npu_core_mask))
        return RK_NPU_ERR_PARAM;

    I8KnMemoryInfo info{};
    uint64_t max_input_bytes = 0;
    uint64_t max_output_bytes = 0;
    uint64_t gemm_commands = 0, gemm_tasks = 0;
    for (int offset = 0; offset < config.K; offset += config.k_tile) {
        const int kt = std::min(config.k_tile, config.K - offset);
        const rk_npu_matmul_i8_config mm = make_wave_config(config, kt);
        rk_npu_matmul_sizes sizes{};
        const int rc = query_i8_n_tiled(&mm, n_tile, &sizes);
        if (rc != RK_NPU_OK) return rc;
        max_input_bytes = std::max(max_input_bytes, sizes.input_bytes);
        max_output_bytes = std::max(max_output_bytes, sizes.output_bytes);
        info.weight_bytes += sizes.weight_bytes;
        info.control_bytes += sizes.regcmd_bytes + sizes.task_bytes;
        gemm_commands += sizes.regcmd_bytes;
        gemm_tasks += sizes.task_bytes;
        ++info.wave_count;
        info.workspace_buffer_count += 2; /* regcmd + task for this wave */
    }
    const uint32_t input_slots = config.npu_reduce ? info.wave_count : std::min<uint32_t>(info.wave_count, 2);
    const uint32_t output_slots = std::min<uint32_t>(info.wave_count, 3);
    info.input_bytes = max_input_bytes * input_slots;
    info.output_bytes = max_output_bytes * output_slots;
    info.workspace_buffer_count += input_slots + output_slots;
    info.weight_buffer_count = 1; /* one packed-B arena per matrix */
    if (config.npu_reduce) {
        uint64_t control = 0, data = 0;
        I8DpuChain::memory(config, gemm_commands, gemm_tasks, control, data);
        info.control_bytes += control;
        info.output_bytes += data;
        info.workspace_buffer_count += 2 + (config.npu_dequant ? 2 : 0);
    }
    *out = info;
    return RK_NPU_OK;
}

int query_i8_kn_weight_memory(const I8KnWeightConfig& config,
                              I8KnMemoryInfo* out) {
    if (!out || config.K <= 0 || config.N <= 0 || config.k_tile <= 0 ||
        config.k_tile > config.K)
        return RK_NPU_ERR_PARAM;
    I8KnMemoryInfo info{};
    for (int k0 = 0; k0 < config.K; k0 += config.k_tile) {
        const int kt = std::min(config.k_tile, config.K - k0);
        const rk_npu_matmul_i8_config mm =
            make_weight_wave_config(config.N, kt);
        rk_npu_matmul_sizes sizes{};
        const int rc = query_i8_n_tiled(&mm, config.N, &sizes);
        if (rc != RK_NPU_OK) return rc;
        info.weight_bytes += sizes.weight_bytes;
        ++info.wave_count;
    }
    info.weight_buffer_count = 1;
    *out = info;
    return RK_NPU_OK;
}

I8KnPlan::~I8KnPlan() {
    release();
}

int I8KnPlan::prepare(rk_npu_iommu_domain* domain,
                      const I8KnPlanConfig& config) {
    I8KnMemoryInfo memory{};
    if (query_i8_kn_memory(config, &memory) != RK_NPU_OK)
        return RK_NPU_ERR_PARAM;
    if (!domain || !domain->ctx || ctx_ || config.M <= 0 || config.N <= 0 ||
        config.K <= 0 || config.k_tile <= 0 || config.k_tile > config.K ||
        config.n_tile <= 0 || config.npu_core_mask == 0 ||
        (config.npu_core_mask & ~7u) != 0 || config.npu_core_mask == 5u ||
        config.npu_core_mask == 6u ||
        config.timeout_ms == 0)
        return RK_NPU_ERR_PARAM;

    const int align_n = std::max(MIN_CHANNEL_TILE,
                                 align_up(config.N, MIN_CHANNEL_TILE));
    const int n_tile = std::min(align_n,
                                align_up(config.n_tile, MIN_CHANNEL_TILE));
    const int n_cores = __builtin_popcount(config.npu_core_mask);
    if (ceil_div(align_n, n_tile) < n_cores)
        return RK_NPU_ERR_PARAM;

    ctx_ = domain->ctx;
    domain_ = domain;
    retain_domain(domain_);
    config_ = config;
    config_.n_tile = n_tile;
    const int count = ceil_div(config.K, config.k_tile);
    waves_.resize((size_t)count);
    a_scale_.resize((size_t)config_.M, 1.0f);
    int rc = RK_NPU_OK;
    uint64_t max_input_bytes = 0;
    uint64_t max_output_bytes = 0;
    for (int w = 0, offset = 0; rc == RK_NPU_OK && w < count; ++w) {
        Wave& wave = waves_[(size_t)w];
        wave.k0 = offset;
        wave.kt = std::min(config.k_tile, config.K - offset);
        wave.mm_cfg = make_wave_config(config_, wave.kt);
        rc = query_i8_n_tiled(&wave.mm_cfg, config_.n_tile, &wave.sizes);
        if (rc != RK_NPU_OK) break;
        max_input_bytes = std::max(max_input_bytes, wave.sizes.input_bytes);
        max_output_bytes = std::max(max_output_bytes, wave.sizes.output_bytes);
        offset += wave.kt;
    }
    input_slot_count_ = config_.npu_reduce ? count : std::min(count, 2);
    input_slot_.resize(size_t(input_slot_count_));
    output_slot_count_ = std::min(count, 3);
    for (int slot = 0; rc == RK_NPU_OK && slot < input_slot_count_; ++slot)
        rc = input_slot_[slot].alloc(domain_, max_input_bytes);
    for (int slot = 0; rc == RK_NPU_OK && slot < output_slot_count_; ++slot)
        rc = output_slot_[slot].alloc(domain_, max_output_bytes);
    for (int w = 0; rc == RK_NPU_OK && w < count; ++w) {
        Wave& wave = waves_[(size_t)w];
        wave.input = input_slot_[input_slot_for_wave(w)].mem;
        wave.output = output_slot_[output_slot_for_wave(w)].mem;
        wave.plan = prepare_i8_n_tiled(domain_, &wave.mm_cfg, config_.n_tile);
        if (!wave.plan) {
            rc = RK_NPU_ERR_NOMEM;
            break;
        }
        rc = bind_i8_core_mask_n_split_io(
            wave.plan, &wave.input, &wave.output, config_.npu_core_mask);
    }
    if (rc == RK_NPU_OK) wave_packed_.assign((size_t)count, 0);
    if (rc == RK_NPU_OK && config_.npu_reduce) {
        std::vector<rk_npu_matmul_i8_plan*> plans;
        std::vector<rk_npu_mem> outputs;
        for (auto& w : waves_) {
            plans.push_back(w.plan);
            outputs.push_back(w.output);
            slice_k0_.push_back(w.k0);
            slice_k_.push_back(w.kt);
            slice_align_in_.push_back(align_up(w.kt, MIN_CHANNEL_TILE));
            slice_dst_.push_back(static_cast<int8_t*>(w.input.vaddr));
        }
        chain_ = std::make_unique<I8DpuChain>();
        rc = chain_->prepare(domain_, config_, plans, outputs);
    }
    if (rc != RK_NPU_OK) release();
    return rc;
}

template<class T>
int I8KnPlan::pack_chain_dynamic_impl(const T* A_rowmajor) {
    if (!ctx_ || !chain_ || !A_rowmajor || waves_.empty())
        return RK_NPU_ERR_PARAM;
    std::fill(wave_packed_.begin(), wave_packed_.end(), 0);
    int rc = RK_NPU_OK;
    for (auto& slot : input_slot_) {
        rc = slot.begin_cpu_write();
        if (rc != RK_NPU_OK) break;
    }
    if (rc == RK_NPU_OK) {
        const bool normal = config_.a_layout == RK_NPU_I8_A_LAYOUT_NORMAL;
        if constexpr (std::is_same<T, uint16_t>::value) {
            if (normal)
                cpu::i8_pack_a_f16_dynamic_normal_split(config_.M, config_.K,
                    wave_count(), slice_k0_.data(), slice_k_.data(), slice_align_in_.data(),
                    A_rowmajor, a_scale_.data(), slice_dst_.data());
            else
                cpu::i8_pack_a_f16_dynamic_native_split(config_.M, config_.K,
                    wave_count(), slice_k0_.data(), slice_k_.data(), slice_align_in_.data(),
                    A_rowmajor, a_scale_.data(), slice_dst_.data(), a_panel_width());
        } else {
            if (normal)
                cpu::i8_pack_a_f32_dynamic_normal_split(config_.M, config_.K,
                    wave_count(), slice_k0_.data(), slice_k_.data(), slice_align_in_.data(),
                    A_rowmajor, a_scale_.data(), slice_dst_.data());
            else
                cpu::i8_pack_a_f32_dynamic_native_split(config_.M, config_.K,
                    wave_count(), slice_k0_.data(), slice_k_.data(), slice_align_in_.data(),
                    A_rowmajor, a_scale_.data(), slice_dst_.data(), a_panel_width());
        }
    }
    // Close every opened access interval, including on an earlier failure.
    for (auto& slot : input_slot_) {
        const int end_rc = slot.end_cpu_access();
        if (rc == RK_NPU_OK) rc = end_rc;
    }
    if (rc == RK_NPU_OK)
        std::fill(wave_packed_.begin(), wave_packed_.end(), 1);
    return rc;
}

int I8KnPlan::pack_chain_dynamic(const uint16_t* A_rowmajor) {
    return pack_chain_dynamic_impl(A_rowmajor);
}

int I8KnPlan::pack_chain_dynamic(const float* A_rowmajor) {
    return pack_chain_dynamic_impl(A_rowmajor);
}

int I8KnPlan::pack_wave_i8_impl(Wave &wave, const int8_t *A_rowmajor) {
    rk_npu_mem &input = wave.input;
    const int align_in = std::max(MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
    int8_t *dst = (int8_t *)input.vaddr;
    std::memset(dst, 0, (size_t)config_.M * align_in);
    if (config_.a_layout == RK_NPU_I8_A_LAYOUT_NORMAL) {
        for (int m = 0; m < config_.M; ++m) {
            std::memcpy(dst + (size_t)m * align_in, A_rowmajor + (size_t)m * config_.K + wave.k0,
                        (size_t)wave.kt);
        }
    } else {
        constexpr int sub_k = 16;
        const int kb_count = align_in / sub_k;
        const int rows_block = a_panel_width() ? a_panel_width() : config_.M;
        // Keep a complete panel's stores adjacent instead of scattering each
        // K16 block across all M panels. Global native keeps its old traversal.
        for (int r0 = 0; r0 < config_.M; r0 += rows_block) {
            for (int kb = 0; kb < kb_count; ++kb) {
                const int local_k = kb * sub_k;
                const int valid = std::min(sub_k, std::max(0, wave.kt - local_k));
                if (valid <= 0)
                    continue;
                for (int m = r0; m < r0 + rows_block; ++m) {
                    std::memcpy(
                        dst + rknpu2_matmul_open::cpu::i8_a_block_offset(config_.M, align_in, m, kb, a_panel_width()),
                        A_rowmajor + (size_t)m * config_.K + wave.k0 + local_k, (size_t)valid);
                }
            }
        }
    }
    return RK_NPU_OK;
}

int I8KnPlan::prepare_f16_dynamic(const uint16_t* A_fp16_rowmajor) {
    if (!ctx_ || !A_fp16_rowmajor)
        return RK_NPU_ERR_PARAM;
    rknpu2_matmul_open::cpu::i8_compute_dynamic_per_token_scale_f16(
        config_.M, config_.K, A_fp16_rowmajor, config_.K,
        a_scale_.data());
    return RK_NPU_OK;
}

int I8KnPlan::prepare_and_pack_wave0_f16_dynamic(
    const uint16_t* A_fp16_rowmajor) {
    if (!ctx_ || !A_fp16_rowmajor || waves_.empty())
        return RK_NPU_ERR_PARAM;

    Wave& wave = waves_[0];
    const int slot = input_slot_for_wave(0);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        const int slice_k0[] = {wave.k0};
        const int slice_k[] = {wave.kt};
        const int slice_align_in[] = {align_in};
        int8_t* dst_slices[] = {
            static_cast<int8_t*>(wave.input.vaddr)};
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_dynamic_native_split(
                config_.M, config_.K, 1, slice_k0, slice_k, slice_align_in,
                A_fp16_rowmajor, a_scale_.data(), dst_slices, a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_dynamic_normal_split(
                config_.M, config_.K, 1, slice_k0, slice_k, slice_align_in,
                A_fp16_rowmajor, a_scale_.data(), dst_slices);
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[0] = 1;
    return rc;
}

int I8KnPlan::pack_wave_i8(int wave_index,
                           const int8_t* A_rowmajor) {
    if (!ctx_ || !A_rowmajor || wave_index < 0 ||
        wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    const int slot = input_slot_for_wave(wave_index);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK)
        rc = pack_wave_i8_impl(waves_[(size_t)wave_index], A_rowmajor);
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[(size_t)wave_index] = 1;
    return rc;
}

int I8KnPlan::pack_wave_f16_dynamic(
    int wave_index, const uint16_t* A_fp16_rowmajor) {
    if (!ctx_ || !A_fp16_rowmajor ||
        wave_index < 0 || wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    Wave& wave = waves_[(size_t)wave_index];
    const int slot = input_slot_for_wave(wave_index);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_native_strided(
                config_.M, wave.kt, align_in, A_fp16_rowmajor + wave.k0,
                config_.K, a_scale_.data(),
                static_cast<int8_t*>(wave.input.vaddr), a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_normal_strided(
                config_.M, wave.kt, align_in, A_fp16_rowmajor + wave.k0,
                config_.K, a_scale_.data(),
                static_cast<int8_t*>(wave.input.vaddr));
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[(size_t)wave_index] = 1;
    return rc;
}

int I8KnPlan::pack_wave_f16_static(
    int wave_index, const uint16_t* A_fp16_rowmajor,
    const float* per_token_scale) {
    if (!ctx_ || !A_fp16_rowmajor || !per_token_scale ||
        wave_index < 0 || wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    Wave& wave = waves_[(size_t)wave_index];
    const int slot = input_slot_for_wave(wave_index);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_native_strided(
                config_.M, wave.kt, align_in, A_fp16_rowmajor + wave.k0,
                config_.K, per_token_scale,
                static_cast<int8_t*>(wave.input.vaddr), a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_normal_strided(
                config_.M, wave.kt, align_in, A_fp16_rowmajor + wave.k0,
                config_.K, per_token_scale,
                static_cast<int8_t*>(wave.input.vaddr));
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[(size_t)wave_index] = 1;
    return rc;
}

int I8KnPlan::prepare_f32_dynamic(const float* A_fp32_rowmajor) {
    if (!ctx_ || !A_fp32_rowmajor)
        return RK_NPU_ERR_PARAM;
    rknpu2_matmul_open::cpu::i8_compute_dynamic_per_token_scale_f32(
        config_.M, config_.K, A_fp32_rowmajor, config_.K, a_scale_.data());
    return RK_NPU_OK;
}

int I8KnPlan::prepare_and_pack_wave0_f32_dynamic(
    const float* A_fp32_rowmajor) {
    if (!ctx_ || !A_fp32_rowmajor || waves_.empty())
        return RK_NPU_ERR_PARAM;
    Wave& wave = waves_[0];
    const int slot = input_slot_for_wave(0);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        const int slice_k0[] = {wave.k0};
        const int slice_k[] = {wave.kt};
        const int slice_align_in[] = {align_in};
        int8_t* dst_slices[] = {static_cast<int8_t*>(wave.input.vaddr)};
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_dynamic_native_split(
                config_.M, config_.K, 1, slice_k0, slice_k, slice_align_in,
                A_fp32_rowmajor, a_scale_.data(), dst_slices, a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_dynamic_normal_split(
                config_.M, config_.K, 1, slice_k0, slice_k, slice_align_in,
                A_fp32_rowmajor, a_scale_.data(), dst_slices);
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[0] = 1;
    return rc;
}

int I8KnPlan::pack_wave_f32_dynamic(
    int wave_index, const float* A_fp32_rowmajor) {
    if (!ctx_ || !A_fp32_rowmajor || wave_index < 0 ||
        wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    Wave& wave = waves_[(size_t)wave_index];
    const int slot = input_slot_for_wave(wave_index);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_native_strided(
                config_.M, wave.kt, align_in, A_fp32_rowmajor + wave.k0,
                config_.K, a_scale_.data(),
                static_cast<int8_t*>(wave.input.vaddr), a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_normal_strided(
                config_.M, wave.kt, align_in, A_fp32_rowmajor + wave.k0,
                config_.K, a_scale_.data(),
                static_cast<int8_t*>(wave.input.vaddr));
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[(size_t)wave_index] = 1;
    return rc;
}

int I8KnPlan::pack_wave_f32_static(
    int wave_index, const float* A_fp32_rowmajor,
    const float* per_token_scale) {
    if (!ctx_ || !A_fp32_rowmajor || !per_token_scale ||
        wave_index < 0 || wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    Wave& wave = waves_[(size_t)wave_index];
    const int slot = input_slot_for_wave(wave_index);
    int rc = input_slot_[slot].begin_cpu_write();
    if (rc == RK_NPU_OK) {
        const int align_in = std::max(
            MIN_CHANNEL_TILE, align_up(wave.kt, MIN_CHANNEL_TILE));
        if (config_.a_layout != RK_NPU_I8_A_LAYOUT_NORMAL) {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_native_strided(
                config_.M, wave.kt, align_in, A_fp32_rowmajor + wave.k0,
                config_.K, per_token_scale,
                static_cast<int8_t*>(wave.input.vaddr), a_panel_width());
        } else {
            rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_normal_strided(
                config_.M, wave.kt, align_in, A_fp32_rowmajor + wave.k0,
                config_.K, per_token_scale,
                static_cast<int8_t*>(wave.input.vaddr));
        }
    }
    const int end_rc = input_slot_[slot].end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc == RK_NPU_OK) wave_packed_[(size_t)wave_index] = 1;
    return rc;
}

int I8KnPlan::run_wave(int wave_index, const I8KnWeights& weights) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.wave_submit", "wave", wave_index,
        "M", config_.M, "K", config_.K, "N", config_.N, "npu_mask", config_.npu_core_mask);
    if (!ctx_ || wave_index < 0 || wave_index >= (int)waves_.size() ||
        !wave_packed_[(size_t)wave_index] ||
        !weights.compatible_wave(*this, wave_index))
        return RK_NPU_ERR_PARAM;
    const int slot = output_slot_for_wave(wave_index);
    int rc;
    { RK_NPU_TRACE_EVENT("rknpu.detail", "w8.submit_buffer_sync", "wave", wave_index);
      rc = input_slot_[input_slot_for_wave(wave_index)].end_cpu_access();
      if (rc == RK_NPU_OK) rc = output_slot_[slot].end_cpu_access(); }
    if (rc != RK_NPU_OK) return rc;
    Wave& wave = waves_[(size_t)wave_index];
    if (weights.compressed())
        return weights.run_compressed(wave_index, config_.n_tile, wave.plan,
                                       config_.timeout_ms);
    const rk_npu_mem* weight = weights.wave(wave_index);
    if (!weight) return RK_NPU_ERR_PARAM;
    return run_i8_core_mask_n_split_prebound(
        ctx_, wave.plan, const_cast<rk_npu_mem*>(weight), config_.timeout_ms);
}

#if __has_include("s02_linear.hpp")
int I8KnPlan::run_t1_f32_dynamic(const I8KnWeights& weights,const float* input,
                                 const float* w_scale,float* output) {
    using namespace s02;
    const auto& c=config_;
    if(!input || !w_scale || !output || c.M!=1 || c.npu_reduce || c.npu_dequant ||
       a_panel_width() || c_panel_width() || weights.compressed() ||
       !weights.compatible(*this) || waves_.empty()) {
        std::fprintf(stderr,"S02_STOP mode=T1 kind=linear bits=8 reason=unsupported-w8-geometry M=%d K=%d N=%d a=%d c=%d\n",
                     c.M,c.K,c.N,int(c.a_layout),int(c.c_layout));
        return RK_NPU_ERR_PARAM;
    }
    try {
        const int padded_n=align_up(c.N,MIN_CHANNEL_TILE);
        const int cores=__builtin_popcount(c.npu_core_mask);
        const int shards=ceil_div(padded_n,c.n_tile);
        if((c.npu_core_mask!=3 && c.npu_core_mask!=7) || shards<cores) return RK_NPU_ERR_PARAM;
        std::array<std::vector<int>,3> columns;
        int next=0;
        for(int slot=0;slot<cores;++slot)
            for(int j=0;j<shards/cores+(slot<shards%cores);++j) columns[slot].push_back(next++*c.n_tile);
        struct State {
            const I8KnPlanConfig& cfg;
            const std::array<std::vector<int>,3>& columns;
            const float *input, *w_scale;
            float *output, *a_scale;
            int padded_n, wave, waves, k0, kt, pk;
            const rk_npu_matmul_i8_plan* vendor;
            bool fixture,threaded;
        } s{c,columns,input,w_scale,output,a_scale_.data(),padded_n,0,wave_count(),0,0,0,nullptr,false,
            std::strcmp(runtime_mode(),"T3")==0};
        uint64_t deadline=0;
        std::vector<std::array<std::vector<std::vector<int32_t>>,3>> injected;
        std::vector<LinearPartials> fixture_views;
        const auto reduce=[](void* opaque,const std::vector<LinearPartials>& views,int only) -> int {
            const auto& x=*static_cast<State*>(opaque);
            if(views.size()!=size_t(x.waves)) return RK_NPU_ERR_SUBMIT;
            std::vector<const int32_t*> ptrs(views.size());
            for(unsigned slot=0;slot<3;++slot) {
                if(only>=0 && unsigned(only)!=slot)continue;
                for(const auto& wave:views)
                    if(wave[slot].size()!=x.columns[slot].size()) return RK_NPU_ERR_SUBMIT;
                for(size_t j=0;j<x.columns[slot].size();++j) {
                    const int col=x.columns[slot][j], pn=std::min(x.cfg.n_tile,x.padded_n-col);
                    const int n=std::min(pn,x.cfg.N-col);
                    for(size_t w=0;w<views.size();++w) {
                        ptrs[w]=reinterpret_cast<const int32_t*>(views[w][slot][j]);
                        if(!x.fixture) {
                            const int rc=w8_partial(slot,j,int(w),col,pn,ptrs[w],nullptr);
                            if(rc) return rc;
                        }
                    }
                    // Match the original one-/two-wave reducer, or fold waves
                    // 1..W-1 into wave 0's native C in order before dequant.
                    int count=x.waves;
                    if(count>2) {
                        auto* acc=const_cast<int32_t*>(ptrs[0]);
                        for(int w=1;w<count;++w) cpu::i8_accumulate_c_native_i32(1,n,ptrs[w],acc,0);
                        count=1;
                    }
                    cpu::i8_reduce_c_native_i32_dequant_f32(1,n,count,ptrs.data(),x.a_scale,x.w_scale+col,
                        nullptr,cpu::ActivationOp::None,x.output+col,0);
                }
            }
            return RK_NPU_OK;
        };
        for(int wave=0;wave<s.waves;++wave) {
            const auto* weight=weights.wave(wave);
            if(!weight || !weight->vaddr) return RK_NPU_ERR_PARAM;
            const auto& v=waves_[wave];
            NativeKey key{this,weights.wave(0)->dma_addr,0,unsigned(domain_->id),c.npu_core_mask,unsigned(wave)};
            if(w8_group_key(key,s.waves,deadline,s.fixture)) return RK_NPU_ERR_SUBMIT;
            s.wave=wave; s.k0=v.k0; s.kt=v.kt; s.pk=align_up(v.kt,MIN_CHANNEL_TILE); s.vendor=v.plan;
            const NativeCall call{&s,
                [](void* opaque,LinearNativeTasks& tasks) -> int {
                    const auto& x=*static_cast<State*>(opaque);
                    for(unsigned slot=0;slot<3;++slot) for(int col:x.columns[slot]) {
                        std::vector<I8GemmBody> base;
                        const int rc=export_i8_n_group(x.vendor,col/x.cfg.n_tile,base);
                        if(rc || base.size()!=1 || base[0].weight_offset!=size_t(col)*x.pk) return RK_NPU_ERR_SUBMIT;
                        const int n=std::min(x.cfg.n_tile,x.padded_n-col);
                        LinearNativeTask t{std::move(base[0].regs),{},0,base[0].weight_offset,
                                           size_t(x.pk),size_t(n)*x.pk,size_t(n)*4};
                        constexpr uint64_t mask=UINT64_C(0xffff00000000ffff);
                        constexpr uint64_t tags[]{0x0201000000001070ull,0x0201000000001110ull,0x1001000000004020ull};
                        t.registers.fill(SIZE_MAX);
                        for(size_t i=0;i<t.words.size();++i) for(unsigned r=0;r<3;++r) {
                            if((t.words[i]&mask)!=tags[r]) continue;
                            if(t.registers[r]!=SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                            t.registers[r]=i;
                        }
                        for(auto r:t.registers) if(r==SIZE_MAX) return RK_NPU_ERR_SUBMIT;
                        t.words.insert(t.words.end(),{0,0x0101000000000014ull,0x0041000000000000ull,0x00810000000d0008ull});
                        tasks[slot].push_back(std::move(t));
                    }
                    return RK_NPU_OK;
                },
                [](void* opaque,std::byte* dest,size_t bytes,unsigned slot) -> int {
                    const auto& x=*static_cast<State*>(opaque);
                    if(bytes!=size_t(x.pk)) return RK_NPU_ERR_SUBMIT;
                    auto* a=reinterpret_cast<int8_t*>(dest);
                    const bool normal=x.cfg.a_layout==RK_NPU_I8_A_LAYOUT_NORMAL;
                    if(x.wave==0) {
                        float private_scale=0;
                        auto* scale=x.threaded && slot!=0?&private_scale:x.a_scale;
                        if(normal) cpu::i8_pack_a_f32_dynamic_normal_split(1,x.cfg.K,1,&x.k0,&x.kt,&x.pk,x.input,scale,&a);
                        else cpu::i8_pack_a_f32_dynamic_native_split(1,x.cfg.K,1,&x.k0,&x.kt,&x.pk,x.input,scale,&a,0);
                    } else {
                        if(normal) cpu::i8_pack_a_f32_quant_normal_strided(1,x.kt,x.pk,x.input+x.k0,x.cfg.K,x.a_scale,a);
                        else cpu::i8_pack_a_f32_quant_native_strided(1,x.kt,x.pk,x.input+x.k0,x.cfg.K,x.a_scale,a,0);
                    }
                    return RK_NPU_OK;
                },nullptr,static_cast<const std::byte*>(weight->vaddr),size_t(weight->size),
                wave+1==s.waves ? unsigned(wave) : 0, wave+1==s.waves ? +reduce : nullptr,true};
            int rc=RK_NPU_OK;
            if(s.fixture) {
                if(wave==0) { injected.resize(s.waves); fixture_views.resize(s.waves); }
                LinearNativeTasks tasks;
                rc=call.build(&s,tasks);
                if(rc) return rc;
                for(unsigned slot=0;slot<3;++slot) if(!columns[slot].empty()) {
                    std::vector<std::byte> a(s.pk);
                    rc=call.pack(&s,a.data(),a.size(),slot);
                    if(rc || tasks[slot].size()!=columns[slot].size()) return RK_NPU_ERR_SUBMIT;
                    auto& local=injected[wave][slot];
                    local.reserve(columns[slot].size());
                    for(size_t j=0;j<columns[slot].size();++j) {
                        const int col=columns[slot][j], pn=std::min(c.n_tile,padded_n-col);
                        local.emplace_back(pn);
                        rc=w8_partial(slot,j,wave,col,pn,nullptr,local.back().data());
                        if(rc) return rc;
                        fixture_views[wave][slot].push_back(reinterpret_cast<const std::byte*>(local.back().data()));
                    }
                }
                if(call.reduce_groups) rc=reduce(&s,fixture_views,-1);
            } else rc=native_linear(key,call,deadline);
            if(rc || w8_commit(unsigned(wave))) return RK_NPU_ERR_SUBMIT;
        }
        return RK_NPU_OK;
    } catch(...) { return RK_NPU_ERR_SUBMIT; }
}
#endif

int I8KnPlan::output_slot_for_wave(int wave) const {
    if (wave <= 0) return 0;
    return 1 + ((wave - 1) & 1);
}

int I8KnPlan::input_slot_for_wave(int wave) const {
    return config_.npu_reduce ? wave : wave & 1;
}

int I8KnPlan::run_chain(const I8KnWeights& weights, const float* a_scale,
                        const float* w_scale, bool dequant) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.chain_submit", "M", config_.M,
        "K", config_.K, "N", config_.N, "waves", waves_.size(),
        "npu_mask", config_.npu_core_mask, "npu_dequant", dequant);
    if (!chain_ || !weights.compatible(*this) || weights.compressed())
        return RK_NPU_ERR_PARAM;
    for (auto packed : wave_packed_) if (!packed) return RK_NPU_ERR_PARAM;
    { RK_NPU_TRACE_EVENT("rknpu.detail", "w8.chain_buffer_sync");
    for (auto& input : input_slot_) {
        int rc = input.end_cpu_access();
        if (rc != RK_NPU_OK) return rc;
    }
    for (int slot = 0; slot < output_slot_count_; ++slot) {
        int rc = output_slot_[slot].end_cpu_access();
        if (rc != RK_NPU_OK) return rc;
    }
    }
    return chain_->run(weights, a_scale, w_scale, dequant);
}

int I8KnPlan::copy_dequant(void* output, bool fp16) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.chain_output_copy", "fp16_output", fp16);
    return chain_ ? chain_->copy_dequant(output, fp16) : RK_NPU_ERR_PARAM;
}

int I8KnPlan::begin_wave_output_cpu_read(int wave) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.output_sync_read", "wave", wave);
    if (!ctx_ || wave < 0 || wave >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    return output_slot_[output_slot_for_wave(wave)].begin_cpu_read();
}

int I8KnPlan::begin_wave_output_cpu_readwrite(int wave) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.output_sync_readwrite", "wave", wave);
    if (!ctx_ || wave < 0 || wave >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    return output_slot_[output_slot_for_wave(wave)].begin_cpu_readwrite();
}

int I8KnPlan::end_wave_output_cpu_access(int wave) {
    RK_NPU_TRACE_EVENT("rknpu.detail", "w8.output_sync_end", "wave", wave);
    if (!ctx_ || wave < 0 || wave >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    return output_slot_[output_slot_for_wave(wave)].end_cpu_access();
}

int I8KnPlan::unpack_partial_i32(int wave_index,
                                 std::vector<int32_t>& dst) const {
    if (!ctx_ || wave_index < 0 || wave_index >= (int)waves_.size())
        return RK_NPU_ERR_PARAM;
    const Wave& wave = waves_[(size_t)wave_index];
    const DomainDataBuffer::CpuAccess access =
        output_slot_[output_slot_for_wave(wave_index)].cpu_access;
    if (access != DomainDataBuffer::CpuAccess::Read &&
        access != DomainDataBuffer::CpuAccess::ReadWrite)
        return RK_NPU_ERR_PARAM;
    dst.assign((size_t)config_.M * config_.N, 0);
    return unpack_i8_c(
        &wave.mm_cfg, &wave.output,
        reinterpret_cast<float*>(dst.data()));
}

int I8KnPlan::release() {
    if (!ctx_) return RK_NPU_OK;
    int rc = RK_NPU_OK;
    chain_.reset();
    for (auto it = waves_.rbegin(); it != waves_.rend(); ++it) {
        Wave& wave = *it;
        if (wave.plan) free_i8_plan(wave.plan);
        wave.plan = nullptr;
    }
    waves_.clear();
    for (int slot = output_slot_count_ - 1; slot >= 0; --slot) {
        const int r = output_slot_[slot].release(ctx_);
        if (rc == RK_NPU_OK && r != RK_NPU_OK) rc = r;
    }
    for (int slot = input_slot_count_ - 1; slot >= 0; --slot) {
        const int r = input_slot_[slot].release(ctx_);
        if (rc == RK_NPU_OK && r != RK_NPU_OK) rc = r;
    }
    a_scale_.clear();
    input_slot_.clear();
    wave_packed_.clear();
    slice_k0_.clear();
    slice_k_.clear();
    slice_align_in_.clear();
    slice_dst_.clear();
    ctx_ = nullptr;
    release_domain(domain_);
    domain_ = nullptr;
    config_ = I8KnPlanConfig{};
    input_slot_count_ = 0;
    output_slot_count_ = 0;
    return rc;
}

int I8KnPlan::k0(int wave) const {
    return wave >= 0 && wave < (int)waves_.size() ? waves_[(size_t)wave].k0 : -1;
}

int I8KnPlan::kt(int wave) const {
    return wave >= 0 && wave < (int)waves_.size() ? waves_[(size_t)wave].kt : -1;
}

const int32_t* I8KnPlan::partial_i32(int wave) const {
    if (wave < 0 || wave >= (int)waves_.size()) return nullptr;
    return (const int32_t*)waves_[(size_t)wave].output.vaddr;
}

const float* I8KnPlan::a_scale() const {
    return !a_scale_.empty() ? a_scale_.data() : nullptr;
}

I8KnWeights::~I8KnWeights() {
    release();
}

int I8KnWeights::prepare(rk_npu_iommu_domain* domain,
                         const I8KnWeightConfig& config,
                         const int8_t* B_rowmajor) {
    if (!domain || !domain->ctx || !B_rowmajor || ctx_ || config.K <= 0 || config.N <= 0 ||
        config.k_tile <= 0 || config.k_tile > config.K)
        return RK_NPU_ERR_PARAM;

    ctx_ = domain->ctx;
    domain_ = domain;
    retain_domain(domain_);
    config_ = config;
    I8KnMemoryInfo memory{};
    int rc = query_i8_kn_weight_memory(config_, &memory);
    if (rc != RK_NPU_OK) {
        release();
        return rc;
    }
    waves_.resize((size_t)memory.wave_count);
    rc = arena_.alloc(domain_, memory.weight_bytes);
    uint64_t weight_offset = 0;
    for (size_t w = 0; rc == RK_NPU_OK && w < waves_.size(); ++w) {
        const int k0 = (int)w * config_.k_tile;
        const int kt = std::min(config_.k_tile, config_.K - k0);
        const rk_npu_matmul_i8_config mm =
            make_weight_wave_config(config_.N, kt);
        rk_npu_matmul_sizes sizes{};
        rc = query_i8_n_tiled(&mm, config_.N, &sizes);
        const uint64_t bytes = sizes.weight_bytes;
        if (rc != RK_NPU_OK) break;
        rc = rk_npu_mem_view(&arena_.mem, weight_offset, bytes, &waves_[w]);
        weight_offset += bytes;
    }
    if (rc == RK_NPU_OK) rc = arena_.begin_cpu_write();
    std::vector<int8_t> b_slice;
    for (size_t w = 0; rc == RK_NPU_OK && w < waves_.size(); ++w) {
        const int k0 = (int)w * config_.k_tile;
        const int kt = std::min(config_.k_tile, config_.K - k0);
        const rk_npu_matmul_i8_config mm =
            make_weight_wave_config(config_.N, kt);
        make_b_slice(config_.N, k0, kt,
                     B_rowmajor, b_slice);
        rc = pack_i8_b(&mm, b_slice.data(), &waves_[w]);
    }
    const int end_rc = arena_.end_cpu_access();
    if (rc == RK_NPU_OK && end_rc != RK_NPU_OK) rc = end_rc;
    if (rc != RK_NPU_OK) release();
    return rc;
}

int I8KnWeights::release() {
    if (!ctx_) return RK_NPU_OK;
    compressed_layouts_.clear();
    compressed_layout_generation_.store(0, std::memory_order_relaxed);
    compressed_ = false;
    const int rc = arena_.release(ctx_);
    waves_.clear();
    config_ = I8KnWeightConfig{};
    ctx_ = nullptr;
    release_domain(domain_);
    domain_ = nullptr;
    return rc;
}

bool I8KnWeights::compatible(const I8KnPlan& workspace) const {
    if (compressed_)
        return same_domain(workspace) && config_.K == workspace.config_.K &&
               config_.N == workspace.config_.N && config_.k_tile == workspace.config_.k_tile;
    if (!same_domain(workspace) ||
        config_.K != workspace.config_.K ||
        config_.N != workspace.config_.N ||
        config_.k_tile != workspace.config_.k_tile ||
        waves_.size() != workspace.waves_.size())
        return false;
    for (size_t w = 0; w < waves_.size(); ++w) {
        const I8KnPlan::Wave& wave = workspace.waves_[w];
        if (wave.k0 != (int)w * config_.k_tile ||
            wave.kt != std::min(config_.k_tile, config_.K - wave.k0) ||
            waves_[w].size < wave.sizes.weight_bytes)
            return false;
    }
    return true;
}

bool I8KnWeights::compatible_wave(
    const I8KnPlan& workspace, int wave_index) const {
    if (compressed_)
        return compatible(workspace) && wave_index >= 0 && wave_index < workspace.wave_count();
    if (!same_domain(workspace) ||
        config_.K != workspace.config_.K ||
        config_.N != workspace.config_.N ||
        config_.k_tile != workspace.config_.k_tile ||
        waves_.size() != workspace.waves_.size() || wave_index < 0 ||
        wave_index >= (int)waves_.size())
        return false;
    const I8KnPlan::Wave& wave = workspace.waves_[(size_t)wave_index];
    return wave.k0 == wave_index * config_.k_tile &&
           wave.kt == std::min(config_.k_tile, config_.K - wave.k0) &&
           waves_[(size_t)wave_index].size >= wave.sizes.weight_bytes;
}

bool I8KnWeights::same_domain(const I8KnPlan& workspace) const {
    return ctx_ && ctx_ == workspace.ctx_ && domain_ && workspace.domain_ &&
           domain_->id == workspace.domain_->id;
}

const rk_npu_mem* I8KnWeights::wave(int index) const {
    return index >= 0 && index < (int)waves_.size()
         ? &waves_[(size_t)index] : nullptr;
}

int I8KnWeights::build_compressed_layout(int n_tile, const int8_t* B,
    const CompressedLayout* source, std::shared_ptr<CompressedLayout>& result) const {
    auto layout = std::make_shared<CompressedLayout>();
    layout->n_tile = n_tile;
    std::vector<uint8_t> payload;
    const int an = align_up(config_.N, 32);
    for (int k0 = 0, wi = 0; k0 < config_.K; ++wi) {
        const int kt = std::min(config_.k_tile, config_.K - k0), ak = align_up(kt, 32);
        std::vector<int8_t> packed;
        if (B) {
            packed.resize(size_t(ak) * an);
            rknpu2_matmul_open::cpu::i8_pack_b_native_n32_k32(kt, config_.N, ak, an,
                B + size_t(k0) * config_.N, packed.data());
        } else {
            if (!source || size_t(wi) >= source->waves.size()) return RK_NPU_ERR_PARAM;
            packed.reserve(size_t(ak) * an);
            int n0 = 0;
            for (const auto& tile : source->waves[wi]) {
                std::array<uint32_t, 16> amounts;
                std::copy(tile.amounts, tile.amounts + 16, amounts.begin());
                std::vector<int8_t> part;
                const int nt = std::min(source->n_tile, an - n0);
                const auto* data = static_cast<const uint8_t*>(source->arena.mem.vaddr) + tile.offset;
                if (tile.compressed) {
                    const int rc = dcomp_decode(data, tile.bytes, amounts, ak, nt, part);
                    if (rc != RK_NPU_OK) return rc;
                } else {
                    if (tile.bytes != size_t(ak) * nt) return RK_NPU_ERR_PARAM;
                    part.assign(reinterpret_cast<const int8_t*>(data),
                                reinterpret_cast<const int8_t*>(data) + tile.bytes);
                }
                packed.insert(packed.end(), part.begin(), part.end()); n0 += nt;
            }
            if (packed.size() != size_t(ak) * an) return RK_NPU_ERR_PARAM;
        }
        layout->waves.emplace_back();
        for (int n0 = 0; n0 < an; n0 += n_tile) {
            const int nt = std::min(n_tile, an - n0);
            DcompEncoded encoded;
            const int rc = dcomp_encode(packed.data() + size_t(n0) * ak, ak, nt, encoded);
            if (rc != RK_NPU_OK) return rc;
            I8CompressedTile tile{};
            tile.offset = payload.size();
            // Do not expand high-entropy or tiny tiles. In particular a 32x32
            // normal stream has a 2048-byte minimum, exceeding its raw tile.
            tile.compressed = encoded.data.size() < size_t(ak) * nt;
            tile.bytes = tile.compressed ? encoded.data.size() : size_t(ak) * nt;
            std::copy(encoded.amounts.begin(), encoded.amounts.end(), tile.amounts);
            layout->waves.back().push_back(tile);
            if (tile.compressed)
                payload.insert(payload.end(), encoded.data.begin(), encoded.data.end());
            else {
                const auto* raw = reinterpret_cast<const uint8_t*>(packed.data()) + size_t(n0) * ak;
                payload.insert(payload.end(), raw, raw + tile.bytes);
            }
        }
        k0 += kt;
    }
    int rc = layout->arena.alloc(domain_, payload.size());
    if (rc == RK_NPU_OK) rc = layout->arena.begin_cpu_write();
    if (rc == RK_NPU_OK)
        std::memcpy(layout->arena.mem.vaddr, payload.data(), payload.size());
    const int end_rc = layout->arena.end_cpu_access();
    if (rc == RK_NPU_OK) rc = end_rc;
    if (rc != RK_NPU_OK) return rc;
    result = std::move(layout);
    return RK_NPU_OK;
}

int I8KnWeights::prepare_compress(rk_npu_iommu_domain* domain,
    const I8KnWeightConfig& config, const int8_t* B) {
    if (!domain || !domain->ctx || !B || ctx_ || config.K <= 0 || config.N <= 0 ||
        config.K > INT32_MAX - 32 || config.N > INT32_MAX - 32 ||
        config.k_tile <= 0 || config.k_tile > config.K) return RK_NPU_ERR_PARAM;
    ctx_ = domain->ctx; domain_ = domain; retain_domain(domain_);
    config_ = config; compressed_ = true;
    std::shared_ptr<CompressedLayout> layout;
    const int nt = align_up(config.N, 32);
    int rc = build_compressed_layout(nt, B, nullptr, layout);
    if (rc == RK_NPU_OK) {
        compressed_layouts_.emplace(nt, std::move(layout));
        compressed_layout_generation_.store(1, std::memory_order_release);
    } else release();
    return rc;
}

int I8KnWeights::run_compressed(int wi, int nt, rk_npu_matmul_i8_plan* plan,
                                uint32_t timeout_ms) const {
    std::shared_ptr<CompressedLayout> layout;
    try {
        std::lock_guard<std::mutex> lock(compressed_mutex_);
        auto it = compressed_layouts_.find(nt);
        if (it != compressed_layouts_.end()) layout = it->second;
        else {
            if (compressed_layouts_.empty()) return RK_NPU_ERR_PARAM;
            auto source = compressed_layouts_.begin()->second;
            int rc = source->arena.begin_cpu_read();
            if (rc == RK_NPU_OK) {
                try { rc = build_compressed_layout(nt, nullptr, source.get(), layout); }
                catch (...) { source->arena.end_cpu_access(); throw; }
            }
            const int end_rc = source->arena.end_cpu_access();
            if (rc == RK_NPU_OK) rc = end_rc;
            if (rc != RK_NPU_OK) return rc;
            compressed_layouts_.emplace(nt, layout);
            compressed_layout_generation_.fetch_add(1, std::memory_order_release);
            // The creation-time full-N stream is only a seed. Drop unused seeds
            // after first binding, avoiding a permanent second full weight copy.
            for (auto p = compressed_layouts_.begin(); p != compressed_layouts_.end();)
                if (p->first != nt && !p->second->used) p = compressed_layouts_.erase(p);
                else ++p;
        }
        layout->used = true;
    } catch (const std::bad_alloc&) { return RK_NPU_ERR_NOMEM; }
    if (wi < 0 || size_t(wi) >= layout->waves.size()) return RK_NPU_ERR_PARAM;
    return run_i8_compressed_prebound(ctx_, plan, &layout->arena.mem,
                                      layout->waves[wi], timeout_ms);
}

uint64_t I8KnWeights::stored_bytes() const {
    if (!compressed_) return arena_.mem.size;
    std::lock_guard<std::mutex> lock(compressed_mutex_);
    uint64_t total = 0;
    for (const auto& item : compressed_layouts_)
        for (const auto& wave : item.second->waves)
            for (const auto& tile : wave) total += tile.bytes;
    return total;
}

} /* namespace rknpu2_matmul_open::detail */
