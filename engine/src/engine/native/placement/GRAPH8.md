# Inkling 2 Mini · 288 + 288 in the full graph

I keep four A76 cores as the default. The 10.81% saving on one
[isolated group](COLUMNS8.md) did not carry over to either full
prompt. The hybrid path won one of four prefill pairs. Median paired
changes were +0.036% prefill, +0.410% decode, +0.113% total elapsed
time and +0.060% total process CPU time. Four pairs cannot resolve
effects this small. Both paths use the same CPU decode code.

I measured one verification request per text followed by four warm
requests in ACCA order on Chart and CAAC on Garden. A is the adaptive
CPU graph and C adds S9. Each row gives the mean of two observations.
Total is the sum of prefill and eight decode forward calls. I exclude
loading, initial packing, verification, greedy selection and output
comparisons. I include routing, input conversion, computation and
synchronization. Process CPU seconds sum all threads. One fully busy
core contributes 100%. Rates and loads are means of per-request ratios.

| Text | Path | Prefill s | tok/s | Decode s | tok/s | Total s | CPU s | CPU % pre / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chart | A76 | 18.162 | 7.048 | 2.628 | 3.044 | 20.790 | 81.743 | 393.2 / 393.1 |
| Chart | S9 + A76 | 18.171 | 7.044 | 2.624 | 3.049 | 20.795 | 81.743 | 393.1 / 392.9 |
| Garden | A76 | 18.136 | 7.058 | 2.633 | 3.038 | 20.770 | 81.653 | 393.2 / 393.0 |
| Garden | S9 + A76 | 18.143 | 7.055 | 2.650 | 3.019 | 20.793 | 81.702 | 393.0 / 392.6 |

| Text and path | Prefill range ms | Decode range ms | Total range ms | Process CPU range ms |
| --- | ---: | ---: | ---: | ---: |
| Chart A | 18131–18193 | 2625–2631 | 20756–20824 | 81649–81838 |
| Chart C | 18167–18175 | 2615–2633 | 20790–20800 | 81738–81747 |
| Garden A | 18135–18137 | 2629–2637 | 20766–20773 | 81617–81688 |
| Garden C | 18137–18148 | 2643–2658 | 20791–20795 | 81687–81717 |

## Why the gain was hard to see

| Text | Layers | Rows in all four slots | Rows on Rocket | Bank setup once | Three warm provider calls combined | Share of prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chart | 9, 14, 16 | 628 | 266 | 396.69 ms | 33.72 ms | 0.186% |
| Garden | 9, 10, 11 | 645 | 265 | 385.03 ms | 35.83 ms | 0.198% |

The adaptive gate ran 29 times per prefill. Each visit routed 128
tokens to eight experts. Of those 29,696 row assignments, about 0.9%
went to Rocket. The row fraction measures coverage of these gates,
not the fraction of model FLOPs. The provider timer includes the CPU
companions and waits, and excludes the graph's final output copy.
Even removing all three calls without any replacement cost would
directly save less than 0.2% of this prefill if everything else
stayed fixed. The original isolated comparison used a packed CPU
control and different row counts. It cannot predict a full graph gain.

I would first rank operators by time in this graph and count the
eligible rows per layer across more prompts. A larger resident cache
would need to repay setup, padding and data movement. I would keep
this path opt-in until it does so on independent requests.

## How the graph uses S9

I added an opt-in path to the native [Inkling graph](../inkling/graph.cpp)
for the pinned Unsloth UD-IQ3_XXS checkpoint. It reads router IDs,
weights, original scales and input rows from the running graph.
I used [Chart](../inkling/chart.txt) and [Garden](../inkling/garden.txt).
The first 128 IDs seed each request. The graph runs all 48 visits
and feeds the greedy choice back for eight single-token forward calls.

A uses the existing 256 MiB adaptive cache on four Cortex-A76 cores.
C uses the same cache and adds three resident groups per text.
During verification I admit the first three distinct eligible physical
layers from 6 through 17. On each IQ3_XXS gate/up visit I choose the
largest remaining expert that fits each slot, breaking ties by lower
ID. The first slot takes 80–109 rows and the other three take 32–50,
32–48 and 32–47. The bank key includes the layer and all four expert
IDs. Missing groups and all single-token calls use CPU.

I gather the current rows and zero-pad to 109, 50, 48 and 47 for
the existing kernels. Rocket pads the first slot to 112. Three NPU
cores run nine submissions of six product tasks for the first expert.
Four CPU workers handle the next two experts and [split the last
expert](COLUMNS8.md) into 288 columns per worker after each of the
second and third waves has submitted all three jobs. I copy back only
valid rows in router order. I still fill newly allocated CPU panels
for subsequent reuse. The remaining experts, down projections and
decode stay on CPU. There is no Mali work.

The [provider](provider8.cpp) runs synchronously inside the
[route callback](../inkling/adaptive.inc). Its timer covers gathering
and padding rows, quantizing the four inputs again, synchronization
and computation. I check for finite values after that timer stops. The rest of the CPU expert queue resumes
after the group. The timing cannot establish how much each of those
steps costs separately.

## Correctness and recovery

I used Codex to implement and test the [graph driver](graph8.cpp).
Before timing each text I compared all four expert outputs in each
selected group with the adaptive A76 kernel, byte for byte. I then
injected a NaN into the first checked group. The graph discarded
all four outputs and let the usual CPU queue recompute them.
The independent [llama.cpp reference](../inkling/placement_oracle.cpp)
checks all 200,058 FP32 logits after prefill and each of the eight
decode steps. I also ran CPU emulation before loading Rocket.

The provider publishes results only after the group succeeds. A
failed dispatch releases both CPU waits and leaves the graph on CPU.
The benchmark treats an unexpected fallback as a failed trial.
I tested output rejection, not a hardware hang. The two-second worker
watchdog aborts a stuck benchmark.

All 18,005,220 FP32 logits matched bit for bit across ten board
requests including the two verification runs. I also compared
2,932,992 gate/up outputs before injecting the two errors.
I counted 162 Rocket submissions, 972 product tasks and 162 interrupts
for six hybrid or verification requests. CPU requests and decode had
zero submissions. Another 151 interrupts came from [qualification](../../../../../kernel/diagnostics/qualification.csv)
and the layer check. The guard recorded 1,136 samples at 1 GHz. Peak
temperature was 70.23 °C. Kernel audit warnings blocked two candidate
boots before module load and the first stock boot after the run.
I repeated admission on fresh boots with the same guard and verified
the final S104-P state by readback.

## Reproduction

I used one ROCK 5B+ with CPUs 4–7 at 2.4 GHz and three Rocket cores
at 1 GHz. Follow the [Inkling build and model pins](../inkling/README.md)
and [reference recipe](../inkling/replay.sh). Set INK_MODEL to the
GGUF and INK_REFERENCES to the directory containing chart.i32,
chart.bin, garden.i32 and garden.bin. Use the same INKLING_GGML and
ROCKET_OBJECTS as for [the column experiment](COLUMNS8.md).
The shared build also checks the [earlier](COLUMNS8.md) gpu.routed file in INPUTS
to generate the batch template. No captured rows enter the live graph.

```sh
INK_GRAPH8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY
python3 -B analyze_graph8.py
python3 -B -m unittest test_graph8
```

The build runs CPU emulation. I ran the Rocket binary under the
board guard. The two Python commands use the [recorded samples](graph8.txt)
without weights. Group lines list physical layer and four pairs of
expert ID and row count. Exact lines give text index, mode, prefill
and decode ms, prefill and decode process CPU ms, adaptive gate visits,
groups, rows, setup ms, provider ms, rejected groups and submissions.
The ledger counts S9 submissions and tasks. No input tensors, token
IDs or model outputs are in this log.
