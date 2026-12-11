// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rk_npu_device_ops.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rknpu2_matmul_open::detail {
namespace {
// DRM_IOCTL_VERSION has native size_t/pointer alignment, not RKNPU packing.
struct DrmVersion {
    int major, minor, patchlevel;
    size_t name_len;
    char* name;
    size_t date_len;
    char* date;
    size_t desc_len;
    char* desc;
};
int open_device(const char* path) { return ::open(path, O_RDWR | O_CLOEXEC); }
void close_device(int fd) { ::close(fd); }
int read_caps(int fd, DeviceCaps* caps) {
    char name[16]{};
    DrmVersion version{};
    version.name_len = sizeof(name);
    version.name = name;
    if (::ioctl(fd, rk_iowr<DrmVersion>(0x00), &version) < 0) return -1;
    if (version.name_len != 5 || std::memcmp(name, "rknpu", 5) != 0) {
        errno = ENODEV;
        return -1;
    }
    rknpu_action action{};
    action.flags = RKNPU_GET_DRV_VERSION;
    if (::ioctl(fd, IOCTL_ACTION, &action) < 0) return -1;
    const uint32_t driver_version = action.value;
    action = {};
    action.flags = RKNPU_GET_IOMMU_EN;
    if (::ioctl(fd, IOCTL_ACTION, &action) < 0) return -1;
    *caps = {driver_version, action.value != 0};
    return 0;
}
template <unsigned long Request, class T>
int call(int fd, T* arg) { return ::ioctl(fd, Request, arg); }
void* map_shared(int fd, std::size_t bytes, off_t offset) {
    return ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
}
int unmap(void* addr, std::size_t bytes) { return ::munmap(addr, bytes); }
int submit_wait(int fd, rknpu_submit& request, SubmitFailure policy) {
    if (::ioctl(fd, IOCTL_SUBMIT, &request) >= 0) return RK_NPU_OK;
    if (policy == SubmitFailure::vendor_reset_then_report) {
        rknpu_action action{};
        action.flags = RKNPU_ACT_RESET;
        ::ioctl(fd, IOCTL_ACTION, &action);
    }
    return RK_NPU_ERR_SUBMIT;
}
}

const rk_npu_device_ops& vendor_device_ops() {
    static constexpr rk_npu_device_ops ops{
        open_device, close_device, read_caps,
        call<IOCTL_MEM_CREATE, rknpu_mem_create>, call<IOCTL_MEM_MAP, rknpu_mem_map>,
        map_shared, unmap,
        call<IOCTL_MEM_DESTROY, rknpu_mem_destroy>, call<IOCTL_GEM_CLOSE, drm_gem_close>,
        call<IOCTL_PRIME_FD_TO_HANDLE, drm_prime_handle>, call<IOCTL_PRIME_HANDLE_TO_FD, drm_prime_handle>,
        call<IOCTL_MEM_SYNC, rknpu_mem_sync>, submit_wait,
    };
    return ops;
}
}
