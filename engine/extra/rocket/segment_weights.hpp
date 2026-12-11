// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace segment_weights {
struct Span { size_t source, length, local; };
// Build from the captured G1 B operand offsets and the corresponding tile
// extents, in submit order. Never infer ownership from a physical core number.
struct Layout {
    size_t bytes=0;
    std::vector<Span> spans;
    std::vector<size_t> task_offsets;

    void add(size_t source, size_t length, size_t arena){
        if(!length || source%16 || length%16 || source>arena || length>arena-source)
            throw std::runtime_error("packed B span out of range or unaligned");
        for(const auto& s:spans){
            if(s.source==source && s.length==length){task_offsets.push_back(s.local);return;}
            if(source<s.source+s.length && s.source<source+length)
                throw std::runtime_error("partially overlapping packed B spans");
        }
        if(bytes>arena-length)throw std::runtime_error("packed B segment too large");
        spans.push_back({source,length,bytes});
        task_offsets.push_back(bytes);
        bytes+=length;
    }
};
}
