# Preparing W4 programs per Rocket core

I added an optional preparation step to the native S02 W4A8 chain.
I use it for M=2 in the native layout, with slots 0 and 1 or all
three slots. These two physical rows encode one activation row.
I left the original path selected by default.

I used the [runtime observations](../../../../kernel/RUNTIME.md)
as a design reference. I used the open register generator and
the existing Rocket transport. I included no vendor code or
command dumps.

## What the engine reuses

At workspace creation I take the column ranges from the existing
tile planner. I check the slot ranges, K waves and destination
offsets. I capture each register body before the compiler links
its tasks. I remove all three buffer addresses and keep the
relocation indices and relative extents in a [per-core plan](s02/s02_w4_plan.hpp).

At first use the [session](s02/s02_runtime.cpp) binds the weights
and device buffers, relocates the commands and seals a program
for each active slot. The workspace holds the templates. The
session owns the actual Rocket buffers. I reuse them across tokens
within the same domain, operator, group, workspace and weight IOVA.
I reject stale bindings if the plan generation, mask, weight address
or size changes on a cache hit. The model weights must stay immutable.
I clear the per-worker output pointers after each reduction and
keep the vector capacity.

## Settings

Set these before creating the workspace in a supervised session.
They do not load Rocket, select the S02 backend or set clocks.

| RK_NPU_ROCKET_W4_PLAN | Preparation on each call |
| --- | --- |
| unset or off | Original on-demand command builder and per-slot packing |
| direct | Each participating slot packs into its own mapped input |
| shared | The caller packs the identical waves once into workspace memory. Each slot copies those bytes inside its CPU access window |

I use RK_NPU_ROCKET_MODE=T1 for serial submission and T3 for
persistent slot workers. Shared packing adds a copy per slot and
uses one extra packed input buffer per eligible workspace. It may
lose to parallel direct packing. Neither mode reuses a previous
token's activations. I keep ordered reduction for fused gate/up
pairs. The plan does not change W8, non-chain W4, attention or GGUF
placement.

## Reproduce the software check

On AArch64 Linux with the [engine prerequisites](../../../../docs/guide/engine-build.md)
and libdrm development headers, run from the project root.

```sh
src=engine/src/kernels/rocket_t1
build=$(mktemp -d)
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DRK_NPU_ENABLE_TRACE=OFF
cmake --build "$build" --target rk_npu_matmul_static -j4
bash "$src/test_plan.sh" "$build"
```

I ran the [test](w4_plan_test.cpp) on a ROCK 5B+ running S104-P,
pinned to A76 cores 4–7 with Rocket unloaded. For K=2,560 and
N=9,216 I checked 18 command bodies and their bindings against
the original compiler, packed inputs byte for byte and 9,216 FP32
outputs against ordered reduction of the same synthetic INT16
partials. I covered direct and shared packing.

I also ran two and three slots in both T1 and T3 with four changing
inputs per case, including a padded final K wave. I counted eight
setups, eight first uses and 24 resident calls. The test checks
stable jobs, worker ownership, stale-plan rejection and invalid
geometry. It uses in-memory I/O and deliberately triggers errors
at the end of the reuse cases.

This checks the host side. I have yet to verify NPU results,
full-model logits, recovery and latency on an active Rocket device.
I will compare off, direct and shared on the same weights and
token IDs before changing defaults.
