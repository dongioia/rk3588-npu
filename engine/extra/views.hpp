// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
namespace r05partial {
struct Span {
    size_t start, size; // INT16 elements in the original full wave
    const int16_t* data;
};
using Wave = std::array<Span,3>;
using Waves = std::array<Wave,2>;
inline const int16_t* resolve(const Wave& spans, size_t offset, size_t count) {
    for (const auto& s : spans) {
        if (offset >= s.start && offset-s.start < s.size &&
            count <= s.size-(offset-s.start)) return s.data+(offset-s.start);
    }
    throw std::runtime_error("R05 SwiGLU span outside a synchronized segment");
}
using Reduce = int (*)(void*, const Waves&, bool);
bool active();
int read_two(const int16_t*, const int16_t*, Reduce, void*);
}
