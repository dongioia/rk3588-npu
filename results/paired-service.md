# Resident CPU and Rocket on the same ROCK 5B+ boot

I ran Qwen3.5-4B on the four big CPU cores with llama-server Q8_0 and
then on the hybrid Rocket W4A8 service with automatic tail selection.
Rocket finished sooner in all 12 pairs. Its advantage was smallest when
both services could reuse the same 128-token prefix.

Each cell shows a median in seconds over three requests, CPU / Rocket.
The last column counts byte-identical response texts. All measured
requests finished at the 16-token limit.

| Input | First text | After first text | HTTP total | CPU total / Rocket total | Matches |
|---|---:|---:|---:|---:|---:|
| Three distinct 256-token excerpts | 10.620 / 3.527 | 3.623 / 2.226 | 14.251 / 5.740 | 2.48× | 0/3 |
| First 64 tokens repeated four times | 10.627 / 2.664 | 3.622 / 2.185 | 14.249 / 4.852 | 2.94× | 3/3 |
| Same 160-token input, reset | 6.591 / 2.326 | 3.607 / 2.144 | 10.210 / 4.470 | 2.28× | 3/3 |
| Same input, 128 tokens reused | 1.508 / 1.036 | 3.617 / 2.180 | 5.125 / 3.216 | 1.59× | 3/3 |

The medians are independent. First text means the first nonempty SSE text
fragment. Time after that fragment includes stream completion. For the
distinct excerpts the two services generated different continuations.
These elapsed times cannot establish equivalent output quality. See the
[fixed-history scores](window-ppl.md) for a separate quality measurement.

I verified 128 cached tokens in each hit, zero in each reset, and checked
CPU prompt evaluation counts against the remaining 32 tokens. Replies
matched the reset controls within each service. Reuse cut median HTTP
time by 49.8% on CPU and 28.0% on Rocket. Rocket saved 1,119 jobs per hit.
Both 256-token cases cost 9,981 jobs each. I left speculative lookup off.
Three excerpts and three repeats of a single cache probe are a small sample.
The CPU ran first, so service order and thermal state remain confounders.

## Reproduction

From the repository root, recompute the medians from the [paired rows](paired-service.json).

```sh
python3 service/paired_service.py results/paired-service.json
python3 service/paired_service.py --schedule windows.json
```

The optional second command takes the same 32 ID arrays as the perplexity
run. It checks their digest and emits label, IDs, output limit and cache
flag in request order. The excerpts start at windows 2, 3 and 4. Each
has 249 distinct contiguous groups of eight IDs. I used greedy sampling,
seed 42, streaming and a single client on loopback. I primed the slot
with one output token before each hit. Both services ran the initial G1
warmup. Only Rocket ran the final G1 control. I excluded warmup, priming
and the final control from the table.

Both Rocket controls reproduced all 129 IDs. I matched 260,835 native jobs
to the three interrupt deltas (90,700, 90,430 and 79,705) on CPU 7.
The accelerator ran at 1 GHz. Peak temperatures were 72.076 °C during
the CPU phase and 73 °C during Rocket. I verified the return to 200 MHz
and the default kernel. This run used the project kernel and the same
engine binary as the window scoring run, with scoring disabled.
