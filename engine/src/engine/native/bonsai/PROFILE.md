# Where the 9B gate spends its time

On my ROCK 5B+, the A76 cores took **14.80 ms** on average for the
whole projection. With Rocket, the CPU work to reconstruct the result
alone took **66.61 ms** along the last worker's path. I would change
the way this kernel returns partial sums before tuning submission.

| Path | Mean ms | Median ms | Range ms |
| --- | ---: | ---: | ---: |
| A76 | 14.80 | 14.69 | 14.67–15.59 |
| Mali Vulkan | 29.35 | 29.28 | 28.15–30.47 |
| Rocket with A76 reduction | 151.75 | 152.28 | 141.74–158.27 |

These are eight timed projections per path on two inputs, with
64 rows, K4096 and 2,304 columns. I compared all 147,456 FP32 values
byte for byte with GGML on every run, including warmups. No differences.
The earlier Rocket median without these timers was 152.21 ms.

| Interval on the Rocket path | Mean ms | Share |
| --- | ---: | ---: |
| Outside the 64 calls, including input copies | 0.31 | 0.20% |
| Call entry to submission | 10.78 | 7.10% |
| Submission | 1.15 | 0.76% |
| Waiting for the output buffer | 70.62 | 46.54% |
| Layout checks | 0.05 | 0.03% |
| A76 reduction | 66.61 | 43.90% |
| End of reduction to return | 2.23 | 1.47% |

During reduction the selected workers used 65.67 ms of thread CPU
time. Across all three workers, reduction used 187.05 CPU-ms per
projection. Even if I could spread that same CPU cost perfectly over
four A76 cores, it would take 46.76 ms. This estimate assumes unchanged
CPU work and stalls. A different layout can change both.

I produce 512 INT32 planes to preserve the two activation scales per
64 weights and the four FP32 lanes per scale. That adds up to 288 MiB
of partial results for 576 KiB of output. I reuse the buffers. With
this layout even perfect command chaining leaves the same data to
reconstruct. I need to reduce the number of intermediate results and
check the order of rounding before trying this in a full model.

## Timing one projection

I used the [same two snapshots and the same projection](PANELS.md#same-9b-gate-on-all-three-devices).
I alternated A76, Vulkan, Rocket with the reverse order. I dropped
the first round per input. The projection timer excludes weight setup,
comparison against GGML and writing the record.

For each of 64 successive blocks, I selected the worker that finished
its reduction last. I split the time from entry to return along that
worker's timeline. The other two workers can overlap any of these
intervals. The selected worker can change between blocks. I report
means so the parts add up. This method describes elapsed time. It
does not measure how busy the NPU was.

The output buffer call covers any remaining queue delay, computation,
interrupt handling and synchronization. Some work may have started
during submission. Reduction includes reading mapped INT32 outputs,
rearranging lanes, applying scales and updating FP32 sums on A76.
Thread CPU time includes memory stalls. I did not measure DRAM traffic.

## Replay

Follow the [gate instructions](PANELS.md#reproduction) with a fresh
build directory and use this build command for the timed variant.

```sh
BONSAI_PROFILE=1 bash build_gate.sh "$root/snapshot" "$root/profiled"
```

I use the same guarded board run as for the original gate. The host
check only emulates the NPU arithmetic. To check the published records
locally, run `python3 -B analyze_phase.py` and `python3 -B test_phase.py`.

[phase.txt](phase.txt) keeps comparison times in ms and phase times in
ns. Each phase row starts with the input and round. The next six fields
cover entry to submit, submission, output wait, checks, reduction and
return. Then come thread CPU times for reduction and wait, followed
by elapsed time inside the 64 calls. The next eight values sum all
workers for submit, wait, checks and reduction, first elapsed time,
then CPU time. These sums overlap. The last three counts identify
which logical worker finished reduction last. I cannot infer physical
core affinity from them.

## Board checks

I pinned the benchmark to CPU 4–7. All 11 joint samples showed both
A76 clusters at 2.4 GHz and Mali and the NPU at 1 GHz. Across ten
Rocket projections I recorded 1,920 submissions and 15,360 interrupts.
The three physical cores accounted for 5,152, 5,120 and 5,088.
I verified the return to my usual kernel after the run.
