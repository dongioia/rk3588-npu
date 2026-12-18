# Progressive reduction for Inkling on RK3588

I kept the [same physical layer 11 expert](BLOCKS.md), Unsloth
UD-IQ3_XXS GGUF, prompt and CPU oracle. The routed sample has 109
rows and 2,304 output columns. I compared the result of each
projection with its unmodified GGML output on every timed call.
Gate/up uses IQ3_XXS and down uses NVFP4. Both retain their original
group factors, activation quantizers and ARM reduction order.

## Four execution paths

- G uses GGML mul_mat_id_ext with one expert, one selected ID per row
  and a prebuilt graph. I supplied the external scale for NVFP4. The
  initial pilot that omitted it stopped at graph construction. I
  discarded that pilot and a later dense baseline in favor of the
  expert operation used by the engine.
- D produces all 72 padded integer planes before reducing them.
- S recycles an eight-plane window for IQ3 and a four-plane window
  for NVFP4. IQ3 retains separate sums for alternating groups and
  accumulates a scaled result once per superblock. NVFP4 keeps four
  FP32 lanes per output until the last group, then sums adjacent pairs.
- F uses four A76 cores and NEON SDOT on packed codebook values.
  Four routed rows share four output columns per tile. The kernel
  accumulates each integer result directly into the floating-point
  reduction. It skips the extra 16 zero coefficients needed for
  Rocket's 32-wide NVFP4 input. This path always runs on CPU.

## Scratch space

| Per projection | All padded INT32 planes | Window INT32 | Additional FP32 lanes | Reduction vs all INT32 planes |
| --- | ---: | ---: | ---: | ---: |
| Gate/up | 70.875 MiB | 7.875 MiB | 0 | 88.89% |
| Down | 70.875 MiB | 3.9375 MiB | 3.8320 MiB | 89.04% |

These are array payloads, excluding inputs, the common FP32 output,
weights, scale tables, provider buffers and allocator overhead.
I compare against the padded 112-row buffer. T5.8 reported 68.98 MiB
for 109 active rows. The benchmark allocates both test buffers to
alternate paths, so the table does not describe process RSS.
The fused CPU loop needs no integer plane arrays.

## Timing

I used four A76 cores, one warm-up per path, then eight measurements
in balanced order. Each path occupied each position twice. Each timing
starts with routed FP32 inputs and ends at FP32 output. It includes
activation conversion, computation, reduction and for Rocket the
provider calls, waits and readback. I excluded graph construction,
weight preparation, routing, verification and file I/O. Only D and S
switch between SDOT and Rocket. G and F stay on the CPU in all runs.

| Run and matrix | GGML G | Deferred D | Streaming S | Fused CPU F | G / F |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu gate | 35.820 | 14.405 | 14.218 | 5.611 | 6.38× |
| cpu down | 9.164 | 18.495 | 19.240 | 3.641 | 2.52× |
| rocket gate | 35.978 | 52.817 | 55.597 | 5.687 | 6.33× |
| rocket down | 9.226 | 57.554 | 61.570 | 3.833 | 2.41× |
| repeat_cpu gate | 35.896 | 14.055 | 14.150 | 6.243 | 5.75× |
| repeat_cpu down | 9.187 | 18.668 | 19.190 | 3.666 | 2.51× |

Times are medians in milliseconds. [Individual rounds](stream_results.json)
include the warm-up separately. I used the CPU path on S104-P before
and after testing Rocket on the project kernel. I compared the reduced
Rocket output files byte for byte with the fused CPU results, then
replayed the two files in the graph. I also ran the fused computation
directly in the graph check. Both checks matched all 144 state tensors
and 600,174 logits, covering the 128-token prompt and two forced steps.
The graph check computes a control projection too. Its callback uses
one GGML worker and the other experts keep their original code.
No full-model speedup follows from these projection timings.

## Costs and limits

In the first CPU series I measured 14.76 ms to expand gate/up weights
and 7.77 ms to pack them for SDOT. Down took 5.07 and 5.27 ms. The
first phase also prepares tables shared by the benchmark variants.
The packed CPU code and scale payload is 6,054,912 bytes for gate/up
and 3,317,760 for down. A persistent implementation should bound the
number of resident experts, account for these costs and retain GGML
for infrequently chosen experts. The benchmark keeps the original
weights and multiple layouts for comparisons.

I would test more routing distributions before selecting a dispatch
threshold. This four-row kernel was measured only on a heavily used
expert. A single decode token cannot replicate that reuse.

## Reproduction on a monitored RK3588 board

Use the CPU test environment from [README.md](README.md) with the pinned
GGML source headers. Run the following in a fresh private directory
under the external temperature, memory and swap guard.

```bash
bash verify_stream.sh MODEL INPUT REFERENCE_DIRECTORY NEW_DIRECTORY
```

For the hardware variant, use the [prefixed W8 provider and submission
ledger](ROCKET.md) and the GGML build from the CPU check. The program
does not load modules, set clocks or supply hardware monitoring.
Only run the two device commands within a qualified Rocket session.
Set FIXTURES to the source directory created by verify_stream.sh.
Keep the files on the board. They include model weights and activations.

```bash
k=$INKLING_GGML
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -DINKLING_ROCKET \
    -I"$k/ggml/include" -I"$k/ggml/src" stream.cpp \
    "$OUT/w8-ledger.o" "$OUT/libw8-provider.a" \
    -Wl,--wrap=g1w8_rocket_submit_tasks_pre -L"$k/build/bin" \
    -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -o stream
export OMP_NUM_THREADS=4
taskset -c 4-7 ./stream rocket gate "$FIXTURES/gate.routed" gate.f32
taskset -c 4-7 ./stream rocket down "$FIXTURES/down.routed" down.f32
```

Pass the directory of the two FP32 outputs as a fifth argument to
verify_stream.sh in a separate run. I checked 3,888 unchained tasks
per projection against the interrupt delta. The full hardware monitor
also accounted for the separate service qualification workload.

On the project kernel the streaming Rocket path took 5.26% longer
for gate/up and 6.98% longer for down than deferred reduction.
The main benefit of streaming was bounded scratch space. The fastest
path for this sample was fused SDOT, 5.75–6.38 times as fast as GGML
for gate/up and 2.41–2.52 times for down across the three series.
I kept the production graph unchanged pending measurements across
experts and end-to-end testing with routing and packing included.

See the [routed gate experiment](HYBRID.md) for whole-graph timings and cache limits.
