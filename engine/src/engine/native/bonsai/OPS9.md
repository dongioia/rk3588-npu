# Where the 64-token prefill spends its time

I measured **5,660.55 ms** outside the 62 gate and up intervals.
Of that, 5,122.25 ms went to Q2_0 matrix products. I would start
with the 31 full down projections. They took 2,185.10 ms and
8,676.55 worker CPU ms. The final one-row down took only 1.77 ms.

| Operator or group | Mean residual ms | Worker CPU ms |
| --- | ---: | ---: |
| Down, all 32 | 2,186.87 | 8,683.32 |
| Joint QKV | 1,121.52 | 4,457.39 |
| Attention gate | 561.04 | 2,225.55 |
| SSM output | 560.84 | 2,222.95 |
| Separate Q | 374.08 | 1,486.74 |
| Attention output | 164.11 | 650.42 |
| Separate K and V | 95.06 | 372.73 |
| Vocabulary output | 36.13 | 143.78 |
| FFN gate and up | 22.59 | 8,479.14 including split work |
| F16 matrix products | 118.03 | 464.60 |
| F32 matrix products | 72.35 | 241.06 |
| All other nodes | 341.37 | 1,050.65 |
| Outside node clocks | 6.55 | unassigned |

Gated delta net alone took 155.74 ms of the other nodes. I found
no single slow layer. The 24 recurrent blocks averaged 179.98 ms
each outside the split intervals. Blocks 3, 7, 11, 15, 19, 23 and
27 averaged 173.51 ms. Block 31 took 83.09 ms. Input and output
accounted for another 0.48 and 36.23 ms.

## What I can move

I will test 2,048 down columns on Mali with 192 weight blocks per
dot, keeping the four FP32 lanes and both activation scales per
block. Joint QKV and separate Q share a 64 by 4,096 input and
8,192 output columns. Together they cost another 1,495.60 ms.
These times measure the work available, not the saving.

Rocket can compute the integer dots. With the [exact layout](BOUNDARY.md)
I would have to return eight int32 partials per 64 weights.
For one full down projection that is 64 × 4,096 × 192 × 8 × 4
bytes, or 1,536 MiB. Even a 192-column slice yields 72 MiB.
In my [smaller gate test](SHARE.md) a 24 MiB slice already lost
to the best CPU and Mali split. I see no evidence for moving down
to Rocket until I can reduce those partials exactly. I did not
test Rocket on this graph.

## Paired check

| Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 8.2862 | 4.8687 | 13.1549 | 13.1473–13.1626 | 30.4748 | 18.7729 | 49.2478 |
| T | 8.2909 | 4.8652 | 13.1561 | 13.1448–13.1701 | 30.4879 | 18.7751 | 49.2630 |

I used the first 64 tokens of Porto, Queue, Garden and Chart and
16 decode steps. I cleared state each time and dropped the first
pair per text. I kept one pair in each order per text. All 24
requests matched the stock backend byte for byte on prompt IDs,
408 greedy choices and 101,314,560 finite logits. Combined time
sums the forward calls only. T added 4.69 ms of prefill on average
with paired changes from −2.69 to +12.12 ms. Its split intervals
averaged 2,630.34 ms. The residual ranged from 5,649.53 to 5,667.42 ms.

## What the timers cover

I repeated the [resident path](LENGTHS.md) on my ROCK 5B+ running
S104-P. I used four A76s at 2.4 GHz and Mali-G610 at 1 GHz. Rocket
stayed unloaded. R and T use the same binary and the same split.
T enables per-node clocks during prefill. Both give Mali 6,144 of
12,288 columns on 62 gate and up matrices. Decode runs on the CPU.

I timed worker zero from just before GGML tries fusion through
the existing node barrier where present. I added no barriers.
I charged fused operations to their first node. I summed thread
CPU clocks across the four workers, including active waits. The
worker intervals can differ at the boundaries. I used process CPU
time around each forward call for the request totals.

For each split matrix I subtracted the measured interval from
entry into the queue callback through the suffix barrier. It
includes concurrent A76 work. I left activation conversion and
any other time outside that interval in the residual. I never
subtract elapsed time from CPU time. The difference between the
prefill and the sum of node times includes framework work, timing
overhead and gaps between nodes.

I assigned nodes from the first input normalization through the
residual add of each block. The embedding and final normalization
and output have separate labels. I checked the block indices
against the source weights. The last block reduces the feed-forward
input to one row. I kept it separate when sizing GPU work.

## Replay

Follow the [same setup](LENGTHS.md#replay) and build the stock
length_oracle first. Use a fresh private directory for each run.

    taskset -c 4-7 bash replay.sh ops9 "$model" "$root"
    python3 analyze_ops9.py "$log" "$root/ops9/ops.raw" nodes9.csv
    python3 summary9.py

Save standard output as the log. I published the [request rows](ops9.txt)
and [timed nodes](nodes9.csv). Run summary9.py here to reproduce the
means and ranges. It prints residual mean, minimum and maximum, then
mean covered, worker CPU and total node time in ms. The CSV gives
the leading node ID, count of extra fused nodes, first source type
and dimensions 0 and 1, and second source dimension 1. For a plain
matrix product these dimensions are K, N and M.
