# Inkling on Rocket with eight tasks per submission

I measured 26.80 ms with eight tasks per submission and native output
reduction, down from 54.06 ms with single tasks. The new path won all
12 paired rounds. The ratio of medians is 2.02×. The median of the
individual paired time reductions is 50.12%.

At eight tasks per submission, removing the intermediate copy cut
the median from 41.95 to 26.80 ms. Increasing the batch to 24 reduced
the submission count again, but took 27.48 ms. Eight won eight of
those twelve comparisons. That small gap may depend on the workload.

Packed A76 remained 4.86 times faster than the best Rocket path.
I kept this implementation in the experiment. These timings cover
a single expert projection during prefill. They do not measure
tokens per second or change the full-model selector.

## ROCK 5B+ results

I discarded one warm-up per mode and reversed the order after each
round. Timings include input preparation, work submission, completion
and reduction with resident weights. Validation runs outside the timer.
All 65 outputs matched the same GGML fixture bit for bit. Each Rocket
call still ran 216 hardware tasks. The ledger recorded 3,627 submissions
and 11,232 tasks across 52 Rocket calls, including warm-up. The interrupt
delta matched the task count.

Three joint clock samples showed 2.4 GHz on the A76 clusters and
1 GHz on Rocket and Mali. The workload used CPUs 4–7. The guard checked
worker affinity and CPU and GPU clocks 15 times. Sampling cannot rule
out changes between reads. I tested only this board.

The service log covered qualification and the projection test.
Across 886 samples Rocket read 1 GHz and the highest recorded
temperature was 67.46 °C. The host connection dropped after the
result was saved. I checked the same boot ID and results on reconnect,
collected the remaining logs and verified the return to the regular kernel.

| Mode | Work | Submissions | Min ms | Median ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 5.476 | 5.510 | 5.616 |
| R | Rocket single group | 216 | 50.453 | 54.063 | 56.614 |
| G | Rocket eight groups, copied | 27 | 40.202 | 41.950 | 43.636 |
| B | Rocket eight groups, native | 27 | 22.559 | 26.797 | 28.042 |
| T | Rocket 24 groups, native | 9 | 25.482 | 27.485 | 29.015 |

## What changed

I reused the [equal-input fixture](SAME.md) for expert 44. Its gate/up
projection has 109 rows, padded to 112, and 2,304 columns. I divided
the columns into three slices of 768. Each worker still runs 72 signed
INT8 products with an inner dimension of 32. The driver accepts several
tasks in one submission. Grouping them changes the number of submissions
without changing the work of the three NPU cores.

R calls the provider for each group. G calls it once per eight groups,
then copies the integer results into row order for the existing reduction.
B reads those results directly in the native four-column layout while
the worker still owns the output buffer. T uses the same reduction with
24 groups per call. Each dot product keeps its own scale. The CPU
reproduces the even and odd FMA chains, the block sum and the final
expert scale in the original order.

One projection produces 74,317,824 bytes of padded INT32 partials.
B and T remove a second, row-ordered copy of those partials. The NPU
still writes them. This figure describes the layout. I did not measure
DRAM traffic or hardware occupancy.

## Tile check

My first build expected one 768-column tile per worker. The grouped
planner selected three 256-column tiles. The benchmark rejected this
shape before the first grouped submission. I excluded that run.
At 24 groups this layout would need 72 tasks per worker, beyond the
64-task limit. I set ROCKET_MM_NT to 768 in this process only. The
provider still checks its buffer budget. Before opening the device
I now check both plans for tile count, width, row capacity and K.
I check the allocated slots and group order again before reduction.

## Reproduction

I used [gregordinary’s Rocket userspace provider](https://github.com/gregordinary/rocket-userspace/tree/12254e48d965abe50b643109f14f9e0f318eeac6)
and adapted the [lxask group handling](../lxask/PLANES32.md).
Initialize the pinned submodule and follow the [fixture and provider
instructions](SAME.md). Set INKLING_GGML and ROCKET_OBJECTS as there.
Run `bash build_bundled.sh INPUTS NEW_OUTPUT` under the CPU guard.
The script checks the provider source hash and builds a private
translation unit. The host pass checks ordering and reduction with
simulated integer outputs. It cannot verify driver behavior.

Within the qualified hardware session run
`OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 taskset -c 4-7 ./bundled rocket INPUTS`
with the same clock, temperature, memory and affinity checks as before.
The Vulkan object checks the same Mali setup as the previous benchmark.
It submits no inference work. Keep the match and ledger lines, then run
`python3 -B analyze_bundles.py bundled.txt`. The last two columns report
the median paired percentage reduction from R and the number of faster
rounds. The script checks the timing records. The executable verifies
the outputs and the board guard independently checks interrupts.
