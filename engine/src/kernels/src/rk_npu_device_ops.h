// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef RK_NPU_DEVICE_OPS_H
#define RK_NPU_DEVICE_OPS_H
#include "rk_npu_internal.h"
#include <cstddef>
#include <sys/types.h>

namespace rknpu2_matmul_open::detail {
// Private transport for the vendor ABI. No vendor descriptor or GEM handle
// is a Rocket token. Rocket uses its independent BO/job contract.
struct DeviceCaps { uint32_t driver_version; bool iommu_enabled; };
enum class SubmitFailure { report, vendor_reset_then_report };
struct rk_npu_device_ops {
    int (*open)(const char*);
    void (*close)(int);
    int (*caps)(int, DeviceCaps*);
    int (*bo_create)(int, rknpu_mem_create*);
    int (*bo_map)(int, rknpu_mem_map*);
    void* (*map_shared)(int, std::size_t, off_t);
    int (*unmap)(void*, std::size_t);
    int (*bo_release)(int, rknpu_mem_destroy*);
    int (*gem_release)(int, drm_gem_close*);
    int (*bo_import)(int, drm_prime_handle*);
    int (*bo_export)(int, drm_prime_handle*);
    int (*bo_sync)(int, rknpu_mem_sync*);
    // Blocking vendor submit includes the wait. On error do not retry;
    // only the core paths that already reset request the historical reset.
    int (*submit_wait)(int, rknpu_submit&, SubmitFailure);
};
[[gnu::visibility("hidden")]] const rk_npu_device_ops& vendor_device_ops();
}
#endif
