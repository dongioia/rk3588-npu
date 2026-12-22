# Q8_0 weight reads in single-token generation

I tested the three [small GGUF files](SMALL.md#reproduction) on the same ROCK 5B+ running S104-P, with four A76s at 2.4 GHz. I left Rocket unloaded and used no GPU kernels. I compared GGML (0), shared gate/up input (1), aligned codes with the original scales (2) and the same codes with lossless scale deltas (3). I applied the last two layouts to gate, up and down in every layer during decode only.

## Accounting

I assigned each of four workers a quarter of the outputs. A panel spans four outputs and two consecutive 32-weight blocks. It has 256 aligned signed bytes. Mode 2 reads eight FP16 scales. Mode 3 reads a 16-bit minimum and eight 12-bit differences between the original bit patterns and that minimum. If the spread exceeds 4,095 or the minimum is 0xffff, I store a sentinel and index in the 14-byte record and keep all eight original scales in a side table. I verified the reconstructed bits for every group at pack time. I kept the four SDOT lanes, separate even and odd sums and original final reduction.

| File | Groups | Exceptions | Original bytes/step | Compact bytes/step |
| --- | ---: | ---: | ---: | ---: |
| 135M | 311040 | 16 | 84602880 | 83981056 |
| 360M | 921600 | 35 | 250675200 | 248832560 |
| Qwen 0.5B | 1225728 | 1279 | 333398016 | 330967024 |

I count 272 bytes per original group and 270 per compact group plus 16 per exception. This is the encoded weight payload for one pass. Cache lines, prefetch, activations and other operators affect physical traffic. I kept the mapped GGUF, one copy of the codes and both scale arrays for this comparison. Peak RSS in the [CSV](traffic.csv) covers that whole process. This experiment increases resident memory.

## Checks and timings

I used one immutable model and a single graph at a time. I qualified each path on Chart and Garden before timing three rounds per prompt, rotating the order and reversing it for Garden. Each request starts with an empty context and runs 16 greedy steps. I excluded loading and first packing. I compared every FP32 logit, ID and text byte to mode 0. I checked the number of products, banks and exceptions. I forced all eligible calls to decline the layout in mode 4 and checked the following stock CPU request in mode 5. I did not induce an allocator failure.

I measured [135M](smol135.traffic.txt), [360M](smol360.traffic.txt) and [Qwen](qwen05.traffic.txt). The compact path beat the aligned layout on average on each file and lost all 18 pairs against GGML. Saving under 0.74% of these bytes gave little room to pay for unpacking. I kept the original CPU default.

I used the [small model build](SMALL.md#reproduction) in a fresh scratch tree with traffic.py in place of small.py. The generator calls small.py itself. I used the same labels, pinned GGML, request and CPU timers. Run python3 traffic_report.py beside these logs to regenerate the CSV. The payload fields are worker banks, groups, exceptions and rejected worker calls. Time changes in the CSV compare paired decode calls with mode 0. I used Codex for the implementation and checks.

## A76 cache refills

I repeated the four paths on the same board and checked numerical identity and fallback again. I used observe.py instead of traffic.py in a fresh build. It reads the A76 PMU type and verifies the event IDs from sysfs. I opened the counters before model initialization, with inheritance for worker threads, excluding kernel and hypervisor time. I required the running and enabled time deltas to match. I left the system perf settings unchanged.

I sampled L1D_CACHE_REFILL (0x03) and L2D_CACHE_REFILL (0x17) around the generation loop, including sampling, copying logits and rendering text. The decode timers still cover only llama_decode. These counters span all graph operators. They cannot isolate the three matrices or measure DRAM bytes. Prefetch and cache policy can change the counts independently of the encoded size.

I kept the [135M](smol135.pmu.txt), [360M](smol360.pmu.txt) and [Qwen](qwen05.pmu.txt) logs separate from the uninstrumented run. Run python3 refill_report.py to regenerate [the table](refills.csv). Each refill record gives text, mode, round and both counts. I report mean refills per step and the median, range and number of decreases in six paired changes against GGML.
