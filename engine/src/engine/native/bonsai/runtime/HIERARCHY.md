# Where to split a Bonsai decode step

## Next change

I would keep [automatic prefill](README.md) at B for 64 tokens,
R for 32 and 128, and A76 elsewhere. For GPU decode I would
start from paired FFN with half the columns on Mali. I would
keep the A76s on the other half, recurrent state and recovery.

I compared the 4,352 bytes of each quantized QKV input, including
scales, with the input to the next attention gate. All 1,536
comparisons per path matched. I would try one wider dispatch
on the 24 recurrent layers. That could reduce 144 submissions
to 120. I have no timing for this change. I need to check shared
graph inputs and weight readiness at runtime, handle different
strides and keep 2,048 gate floats (8 KiB) alive until use.
If either output fails I need both CPU prefixes. Down depends
on the GLU result and SSM output depends on the recurrent update,
so I would keep those separate.

## Time on the calling thread

I measured mean milliseconds per token over four texts per path.
The three middle columns cover paired decode. I include the
separate path in the last column for comparison.

| Role | Submit | CPU suffix | Finish | Paired sum | Separate sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate and up | 1.38 | 50.71 | 11.84 | 63.93 | 82.29 |
| Down | 1.43 | 26.07 | 9.58 | 37.08 | 37.51 |
| QKV and Q | 1.43 | 17.49 | 6.44 | 25.36 | 25.27 |
| Attention gate | 1.38 | 6.69 | 6.18 | 14.25 | 14.38 |
| SSM output | 1.02 | 6.69 | 6.03 | 13.74 | 13.93 |
| All | 6.65 | 107.66 | 40.06 | 154.37 | 173.38 |

The totals ranged from 154.12 to 154.66 ms paired and 173.05
to 173.52 ms separate. Finish fell from 55.48 to 40.06 ms.
The measured intervals account for a 19.01 ms difference.
I cannot explain the whole 55.34 ms per step seen in the
separate [full graph comparison](GROUP.md#results) from these
runs. I would time the graph barriers before tuning the split.

For the two square projections, finish still takes about as
long as the CPU suffix. I would test moving a multiple of 64
columns back to A76 to shorten waits and the reverse to reduce
CPU work. I would only keep a split that improves the target
metric without losing numerical identity, and report the other
metric alongside it.

## Weights and intermediate results

I counted the [actual prefix shapes](mali.cpp) for one token.
Each 64 weights take 20 bytes in the [Mali layout](single.comp)
and 18 in the CPU layout. The A76s compute the other half of
each projection. The last column models the same GPU work on
Rocket if I return eight 32-bit partial sums per block.

| Role | Mali weights MiB | A76 suffix MiB | Rocket partials MiB |
| --- | ---: | ---: | ---: |
| FFN gate and up | 480 | 432 | 768 |
| FFN down | 240 | 216 | 384 |
| QKV and Q | 160 | 144 | 256 |
| Attention gate | 60 | 54 | 96 |
| SSM output | 60 | 54 | 96 |
| Total | 1000 | 900 | 1600 |

These are logical sizes before padding, tiling or cache reuse.
Mali returns 2.625 MiB of FP32 outputs. I also retain the CPU
prefixes (another 900 MiB in this accounting) for recovery and
other routes. This table excludes other operators, the original
model and scratch space. It cannot predict RSS or DRAM traffic.

I would keep the two FFN banks adjacent and try packing pairs of
original half-precision weight scales into one word. Expanding
them before FP32 multiplication could save 100 MiB across these
Mali weights. I have yet to test the cost of unpacking, alignment
or sharing this layout with prefill.

## Why I leave Rocket out

In my [earlier 64-row gate test](../SHARE.md) the A76 and Mali
split took 11.12 ms. Rocket took 110.13 ms with 288 MiB of
partials. Assigning only 192 columns to Rocket alongside Mali
still took 19.83 ms with 24 MiB. Those measurements apply to
one 4,096 by 2,304 gate at prefill. I did not run Rocket here.

For single-row decode I need two independent scales and four
[accumulation lanes per half](../BOUNDARY.md). A lane adds
eight products with magnitude at most 2 × 128 each. A signed
16-bit result could hold the bound of 2,048, but that still
leaves 800 MiB per step in this model. I have no verified
hardware path for that encoding. Before moving weights I would
require an exact on-device reduction that preserves scale order
and FP32 rounding, then compare a real slice including packing,
synchronization and CPU time against the current A76 and Mali split.

## Reproduction and limits

I used the [same board and graph](GROUP.md#checks), S104-P,
A76 cores 4–7 at 2.4 GHz and Mali-G610 at 1 GHz. I primed with
one paired Porto request, then alternated the order across
Porto, Queue, Garden and Chart. I checked [all nine requests](group_profile.txt)
against stock choices and FP32 logit digests. Each had B prefill
at 64 tokens and 16 decode steps. I use [the uninstrumented
pairs](GROUP.md#results) for prefill, decode and total time.

Follow the [recovery setup](SINGLE.md#reproduction) in a fresh
directory. Substitute [profile_group.cpp](profile_group.cpp)
for reject_single.cpp and group-profile for recovery. Run
`python3 placement_group.py` on the [interval records](intervals.txt).
Each line gives the group, call count, three elapsed times in
nanoseconds and the number of equal inputs. Groups 0 through 5
are separate gate/up, down, QKV/Q, attention gate, SSM output
and paired gate/up. The program drops the prime.

I timed the submission callback, the interval until worker zero
returned from its CPU suffix, then the completion callback.
Completion includes waiting and copying. GPU execution can
overlap the suffix. These intervals exclude work outside the
callbacks and their intervening suffix, including quantization
and later graph barriers. They cannot measure GPU occupancy,
pure fence time or the speedup from removing any one operation.
