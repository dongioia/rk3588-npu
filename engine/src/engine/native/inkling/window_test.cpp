// SPDX-License-Identifier: AGPL-3.0-only
// Exercise chronological order, including unaligned and single-token updates.
#include "graph.cpp"
#include <iostream>

int main() {
    size_t max_bytes[2]{};
    for (bool local : {false, true}) {
        for (int batch = 1; batch <= 128; ++batch) {
            History h;
            for (int pos = 0; pos < LIMIT;) {
                int n = std::min(batch, LIMIT - pos);
                h.advance(pos, local);
                int offset = pos - h.base;
                int len = ((offset + n + 255) / 256) * 256;
                require(h.base >= 0 && h.base <= (local ? std::max(0, pos - 1023) : 0),
                        "missing attention history");
                require(len <= (local ? 1280 : LIMIT), "oversize");
                for (auto *buf : {&h.k, &h.v}) {
                    if (buf->size() < size_t(len) * KV) {
                        buf->reserve(size_t(len) * KV);
                        buf->resize(size_t(len) * KV);
                    }
                    int tag = buf == &h.k ? 1 : 4097;
                    for (int i = 0; i < offset; ++i)
                        require((*buf)[i * KV] == tag + h.base + i, "stale history");
                    for (int i = 0; i < n; ++i)
                        (*buf)[(offset + i) * KV] = tag + pos + i;
                }
                size_t bytes = (h.k.capacity() + h.v.capacity()) * sizeof(ggml_fp16_t);
                max_bytes[local] = std::max(max_bytes[local], bytes);
                pos += n;
            }
        }
    }
    std::cout << "KV capacity bytes " << 8 * max_bytes[0] + 40 * max_bytes[1] << '\n';
}
