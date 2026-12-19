# Inkling gate/up on equal inputs

I replayed [the three routed experts](../inkling/TRIAD.md) with the
original IQ3_XXS scales. I compared the same 109 rows and all 2,304
output columns on each backend. Then I timed all three experts together.
All 72 calls matched the GGML fixtures byte for byte, including the
warm-up. Each row below gives eight timed calls with alternating order.
Weights were ready before timing. Timings include activation input
preparation and output reduction. They exclude the following activation
function, the rest of the model and validation.

| Mode | Work | Min ms | Median ms | Max ms |
| --- | --- | ---: | ---: | ---: |
| C | GGML CPU, 109 | 35.823 | 35.873 | 35.994 |
| A | Packed A76, 109 | 5.500 | 5.517 | 5.647 |
| V | Vulkan, 109 | 24.794 | 31.531 | 34.697 |
| N | Rocket and ARM reduction, 109 | 47.645 | 53.865 | 57.069 |
| B | Packed A76, 109 + 50 + 48 | 10.386 | 10.434 | 10.601 |
| D | A76, 109 + 48 alongside Vulkan, 50 | 11.393 | 11.683 | 11.958 |
| S | Rocket, Vulkan, A76 in sequence | 58.641 | 68.674 | 70.362 |
| P | Rocket, Vulkan, A76 in parallel | 72.167 | 74.499 | 76.134 |

S and P assign 109, 50 and 48 rows respectively. P reserves one A76
for Rocket and three for the packed CPU projection. S can use all four
per stage. This changes the available workers per branch. I cannot
attribute the slowdown to memory bandwidth. The final Vulkan fence
wait fell from 3.247 ms in D to 0.025 ms in P while total time increased.
The host wait alone gives no measure of GPU utilisation.

Rocket ran 5,832 jobs across three cores, including warm-up, with
5,832 completions. This counts 72 groups per core per call. The NPU
path pads to 112 rows. Two clock samples during the short run read
2.4 GHz on both A76 clusters and 1 GHz on Mali and Rocket. Sampling
cannot rule out excursions between reads. I restricted the workers
to CPU 4–7. I kept the original CPU path for this projection.

## Paired replay

I ran a separate control after returning to the regular kernel. The
same four A76 workers computed 109 and 48 rows. Mali computed 50.
I kept both allocations, input, queue and clocks fixed and changed
only where the host waits. I discarded the first pair and alternated
order for 32 pairs. Every result matched the same fixtures.

| Wait location | Total ms | CPU branch ms | Submit through host completion, including preparation, ms | Final join ms |
| --- | ---: | ---: | ---: | ---: |
| S, before CPU | 18.792 | 7.491 | 11.300 | 0 |
| D, after CPU | 11.522 | 7.840 | 11.522 | 3.406 |

Overlapping work saved 7.27 ms against serial dispatch despite a
4.7% CPU slowdown. The GPU interval is a host upper bound. Its end
depends on when the CPU checks the fence. I did not measure device
timestamps or DRAM traffic. The packed CPU control in the first
experiment still finished earlier. I only carried the smaller
[1,024-column split](REUSE.md) into the graph experiment.

## Reproduction

Use the [triad fixtures and provider](../inkling/TRIAD.md). Set
INKLING_GGML to the directory containing src and build, and ROCKET_OBJECTS
to the provider output directory. Under the board guard run
`bash run_same.sh INPUTS NEW_OUTPUT` to build both binaries, exercise
the host substitute and collect the pair control. The host substitute
cannot validate Rocket. In the qualified Rocket session run
`./same rocket INPUTS` from the output directory with the same four
CPU pins and OpenMP settings. Keep the match and ledger lines for
Rocket and the pair lines for the two-device replay. Run
`python3 -B validate_same.py same.txt pair.txt` to check order, timings
and counts in the published files. The binaries enforce bit equality.
