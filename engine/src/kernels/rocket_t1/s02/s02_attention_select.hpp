// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>

namespace s02 {
inline constexpr char attention_node[] = "/dev/accel/accel0";
struct Selection { bool t1, fixture; };
inline Selection read_selection() {
    const char* name=std::getenv("RK_NPU_S02_BACKEND");
    if(name && std::strcmp(name,"T1") && std::strcmp(name,"adapter"))
        throw std::invalid_argument("invalid S02 backend");
    const char* fixture=std::getenv("RK_NPU_S02_FIXTURE");
    if(fixture){
        if(std::strcmp(fixture,"1"))throw std::invalid_argument("invalid S02 fixture");
        struct stat st{};
        for(const char* path : {"/dev/accel","/dev/dri"})
            if(::stat(path,&st)==0 || errno!=ENOENT)throw std::invalid_argument("S02 fixture requires no accelerator");
    }
    return {!name || !std::strcmp(name,"T1"),bool(fixture)};
}
inline const Selection& cache_selection(){static const auto selection=read_selection();return selection;}
// Zero until the existing shadow open succeeds; optional fixture is bound by
// the same selection as the cache. No setup call modifies the deadline.
uint64_t attention_deadline(bool fixture,unsigned timeout_ms);
} // namespace s02
