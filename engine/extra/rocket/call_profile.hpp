// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <linux/sync_file.h>
#include <type_traits>
#include <utility>

namespace call_profile {
struct Row {
    uint64_t cpu_ns{}, a_copy_ns{}, c_copy_ns{}, bo_sync_ns{}, submit_api_ns{},
        submit_ioctl_ns{}, master_ns{}, wait_api_ns{}, fence_ioctl_ns{}, poll_ns{},
        bo_ioctl_ns{}, early_fence_ns{}, bo_view_bytes{}, bo_object_bytes{}, prep{}, fini{}, submits{},
        prime{}, export_fence{}, fence_info{}, fence_info_ok{}, polls{}, unknown{};
};
inline thread_local Row* active = nullptr;
inline thread_local bool spin_wait = false;
inline thread_local uint64_t spin_limit = 0;
struct JobTrace {
    uint64_t sequence{}, submit_begin{}, submit_end{}, export_end{}, poll_begin{}, poll_end{}, detail_ns{};
    uint32_t submit_handle{}, wait_handle{}, tasks{}, flags{}, polls{}, count{};
    int fence_fd{-1}, detail_rc{}, submit_fd{-1}, export_drm_fd{-1}, wait_drm_fd{-1};
    uint32_t export_handle{}, spin_probes{}, blocking_calls{};
    int cpu_wait_start{-1}, cpu_wait_return{-1};
    sync_fence_info fence{};
    sync_file_info file{};
};
inline thread_local JobTrace* jobs = nullptr;
inline thread_local JobTrace* current = nullptr;
int capture_writer(int drm, uint32_t handle);
inline uint64_t now(clockid_t id = CLOCK_MONOTONIC) {
    timespec ts{};
    if (clock_gettime(id, &ts)) std::abort();
    return uint64_t(ts.tv_sec)*1000000000 + uint64_t(ts.tv_nsec);
}

template<class F>
inline decltype(auto) measure(uint64_t Row::*field, F&& call) {
    auto* row = active;
    if (!row) return std::forward<F>(call)();
    const auto begin = now();
    if constexpr (std::is_void_v<decltype(std::forward<F>(call)())>) {
        std::forward<F>(call)();
        const int saved=errno;
        row->*field += now()-begin;
        errno=saved;
    } else {
        auto result = std::forward<F>(call)();
        const int saved=errno;
        row->*field += now()-begin;
        errno=saved;
        return result;
    }
}
inline void bo(uint64_t view, uint64_t object) {
    if (auto* row = active) {
        row->bo_view_bytes += view;
        row->bo_object_bytes += object;
    }
}
}
