// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "rocket_submit.hpp"
namespace t2::npu {
struct MappedBo { Bo bo; Mapping map; };
// The campaign admits the module/build externally. No fallback node/driver.
int open_rocket_node(const char*,Abi);
// No teardown on an uncertain job: here the caller has proved idleness or
// setup failed before a native job was attempted.
Result create_mapped_rocket_bo(int fd,Id id,uint32_t bytes,MappedBo*);
Result destroy_idle_mapped_rocket_bo(int fd,const MappedBo&);
RocketIo linux_rocket_io();
}
