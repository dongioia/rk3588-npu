// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "s02_attention_select.hpp"
#include "s02_kv_storage.hpp"
#include "runtime.hpp"
#include "stage.hpp"
#include <map>

namespace rknpu2_matmul_open::attention { struct Graph; }
namespace s02 {
struct AttentionCache {
    const rocket_t1::Runtime runtime=rocket_t1::Runtime::initialize();
    const bool fixture;
    std::unique_ptr<rocket_t1::Io> io;
    rocket_t1::Domain domain;
    std::unique_ptr<KvStorage> kv;
    // At most one graph per aligned span for the fixed cache geometry. The
    // cache owns the graph and the contexts pinned by its sealed commands.
    std::map<int,std::shared_ptr<rknpu2_matmul_open::attention::Graph>> graphs;
    AttentionCache(bool fixture,std::unique_ptr<rocket_t1::Io> device,unsigned id)
        :fixture(fixture),io(std::move(device)),domain(*io,id,runtime.settings().mode){}
};
} // namespace s02
