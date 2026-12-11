// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sequence {
struct Strategy {
    int ordinal, bits, k, n, kt, nt, mask, domain, pipeline, threads, cpu_mask,
        a_layout, timeout_ms, calls, fused;
    int rows=1, mt=1;
};
struct Region { size_t a, b, c, abytes, bbytes, cbytes; int wave, n0, n; int m0=0, m=2; };
struct Group { std::vector<std::vector<Region>> segment; };
std::vector<Group> groups(const Strategy&);
struct Check { const std::vector<int32_t>* partial; bool fixture; };
void configure(const char* device, uint64_t deadline, bool fixture);
void begin_row(const Strategy&, const Check*);
unsigned end_row();
uint64_t bo_bytes();
void release_rows();
}
