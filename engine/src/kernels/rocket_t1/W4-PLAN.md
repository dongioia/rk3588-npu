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

## Qwen3.5 4B on Rocket

I tested the W4A8 checkpoint on one ROCK 5B+ on 20 December 2026.
I kept the standard adapter as the default. My experimental switch
`RK_NPU_S02_DECODE_CHAINS=1` runs single-row W4 chains through S02
after qualification. I kept the original adapter for the initial
partial checks, prefill, non-chain rows and W8. The switch requires
the adapter backend and a real device.

In this comparison **off** still runs S02. It builds commands at
first binding and reuses them. Direct and shared prepare templates
when the workspace is created. All three reuse the bound program.
Only shared packs each activation once and copies it to each slot.
I tested serial T1 on three slots. I compare T3 separately below.
These measurements cover W4A8 only.

Shared cut median HTTP time by 194 ms (0.75%) and CPU time by
70 ms (0.31%) relative to off. CPU utilization rose by 0.37 percentage
points. All three paths submitted the same number of jobs. With only
one boot per mode I cannot separate a small packing gain from
boot-to-boot variation. I restored the original slot, verified the
200 MHz park and checked the return to S104-P after each run.

### Warm requests

| W4 mode | n | Prefill s | Input tok/s | First text s | Decode s | Decode tok/s | HTTP s | CPU s | CPU % | Stream tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 3 | 5.5930 | 91.5435 | 5.6029 | 20.4579 | 6.2568 | 26.0536 | 22.5200 | 86.4205 | 6.2562 |
| direct | 3 | 5.5660 | 91.9868 | 5.5760 | 20.4520 | 6.2586 | 26.0292 | 22.4400 | 86.5951 | 6.2581 |
| shared | 3 | 5.5883 | 91.6196 | 5.5981 | 20.2595 | 6.3180 | 25.8592 | 22.4500 | 86.7857 | 6.3175 |

### Individual requests

| W4 mode | Run | Prefill s | Input tok/s | First text s | Decode s | Decode tok/s | HTTP s | CPU s | CPU % | Stream tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 5.5679 | 91.9555 | 5.5781 | 20.4739 | 6.2519 | 26.0536 | 22.5300 | 86.4755 | 6.2514 |
| off | 2 | 5.5930 | 91.5435 | 5.6029 | 20.4579 | 6.2568 | 26.0626 | 22.5200 | 86.4075 | 6.2562 |
| off | 3 | 5.5967 | 91.4824 | 5.6064 | 20.4389 | 6.2626 | 26.0471 | 22.5100 | 86.4205 | 6.2620 |
| direct | 1 | 5.5823 | 91.7188 | 5.5929 | 23.3720 | 5.4766 | 28.9664 | 22.4400 | 77.4691 | 5.4763 |
| direct | 2 | 5.5660 | 91.9868 | 5.5760 | 20.1946 | 6.3383 | 25.7724 | 22.4200 | 86.9923 | 6.3378 |
| direct | 3 | 5.5658 | 91.9904 | 5.5756 | 20.4520 | 6.2586 | 26.0292 | 22.5400 | 86.5951 | 6.2581 |
| shared | 1 | 5.5834 | 91.7011 | 5.5937 | 20.1692 | 6.3463 | 25.7646 | 22.3600 | 86.7857 | 6.3458 |
| shared | 2 | 5.5883 | 91.6196 | 5.5981 | 20.2595 | 6.3180 | 25.8592 | 22.4500 | 86.8162 | 6.3175 |
| shared | 3 | 5.6107 | 91.2536 | 5.6202 | 20.2798 | 6.3117 | 25.9018 | 22.4500 | 86.6734 | 6.3111 |

I took the median of each column independently. I used the engine's
prefill and decode model timers for 512 inputs and 128 decode calls.
I measured the first nonempty text and the full stream from the
loopback client. Stream throughput divides 128 by the time from
first text through stream closure. Process CPU is the change in
user plus system ticks from /proc/PID/stat over the full HTTP request.
100% means one full core. It excludes the client and guard.

I used one protected boot per mode in table order, with a fresh
resident process each time. I ran one qualification request followed
by three timed requests. I kept the slow first direct run. Its model
decode took 23.37 s. I cannot isolate the cause from these counters.
The [standard adapter result](../../../../results/resident-http.md)
comes from a different build and session. I did not pair those runs.

### Checks and settings

I compared all 32,033,280 FP32 logits and 198 sampled hidden vectors
by SHA-256 against the [archived G1 W4A8 reference](../../../../results/live-logits.md)
during qualification. I checked the text and all 129 IDs on every
request, including qualification. I disabled prompt reuse, draft
and lookup. Each request retired 70,527 jobs with matching IRQs on
CPU 7. I checked 58,254 native chain calls per process, with zero
planned calls for off and 58,254 for each prepared mode. The adapter's
task and batched-job diagnostics cover only its own submissions.
I used the combined job count and physical IRQs for the cross-check.

I built the [server](../../../build.sh) with TARGET=server and
CARGO_NET_OFFLINE=true. Binary SHA-256 was
`19d9b761bd9d2820eb28ab2b04c4ac222dbd47d545ff2dabcc34eeee58cb3741`.
I used 7.4.0-rc4-npu-repo with batch submission, NPU at 1 GHz,
A76 cores 4–7 at 2.4 GHz and context 4096. I used the same private
G1 window with streaming completions, temperature zero and seed 42.
I excluded startup, first binding and qualification from warm timings.
I did not time these setup costs separately.

I used these settings inside the supervised session with its existing
deadline, input checks and restore procedure. I changed only
RK_NPU_ROCKET_W4_PLAN between off, direct and shared.

```text
RK_NPU_S02_BACKEND=adapter RK_NPU_S02_DECODE_CHAINS=1
RK_NPU_ROCKET_MODE=T1 RK_NPU_ROCKET_PROFILE=0 RK_VALIDATE_IDS=1
ROCKET_CPU_AFFINITY=4-7 OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 RAYON_NUM_THREADS=4
V10_GQA_FAST=1 V10_GQA_FAST_ROWS=1 V10_PREFILL_ROCKET=1 V10_N2_MASTER=1 V10_N4_PROBE=0
RK_NPU_ATTN_LUT_EXP=0 RK_NPU_ATTN_PIPELINE=0 N4G_ROCKET=1 N4G_TIMING=1
N4I_FP16=B N4J_M2=B N4J_PROFILE=0 N4I_DECODE=1 N4I_RSS_CAP_KIB=16777216
N4O_FP16_FRAME=0 N4N_PROFILE=0 N4Q_DIRECT_WAIT=1 N4P_W4_PIN=0 RUST_LOG=info
```

I used RK_G1_TRACE for the first request only. I kept model data,
traces and token arrays private. I checked the launcher fallback
with its tests. I did not inject a device failure during inference.

## Shared packing with three submission workers

I kept T1 for this workload. With three persistent [workers](transport.cpp)
I spent 13.0% longer in decode and 8.7% more CPU time per HTTP
request. The 43 ms prefill saving did little to offset the extra
2.63 s in decode. I did not isolate the cost of waking workers
from driver or memory contention.

I repeated the shared run above with RK_NPU_ROCKET_MODE=T3.
Both modes used all three Rocket cores. I reused the same binary,
input and reference across separate boots. I checked the logits
and hidden states during qualification and all 129 IDs and the
text on each request. I counted 58,254 planned calls and 282,108
jobs with matching IRQs including qualification. I verified the
return to S104-P. I left the adapter and CPU fallback unchanged.

I compare three warm requests per boot on one board. Times are
seconds. CPU covers the server over the HTTP request.

| Mode | Run | Prefill | First token | Decode | Steps/s | HTTP | CPU | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 1 | 5.58336 | 5.59367 | 20.16922 | 6.34631 | 25.76461 | 22.36000 | 86.78572 |
| T1 | 2 | 5.58833 | 5.59815 | 20.25950 | 6.31802 | 25.85923 | 22.45000 | 86.81618 |
| T1 | 3 | 5.61073 | 5.62018 | 20.27984 | 6.31169 | 25.90185 | 22.45000 | 86.67336 |
| T3 | 1 | 5.54487 | 5.55516 | 22.70244 | 5.63816 | 28.25958 | 24.36000 | 86.20086 |
| T3 | 2 | 5.56266 | 5.57231 | 22.91137 | 5.58675 | 28.48552 | 24.43000 | 85.76288 |
| T3 | 3 | 5.53744 | 5.54699 | 22.89205 | 5.59146 | 28.44091 | 24.40000 | 85.79190 |
