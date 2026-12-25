# Qwen3.5 4B service: CPU latency and prefill settings

24–25 December 2026 · ROCK 5B+ 24 GB · Linux 7.4-rc4 with the 18 patches · NPU 1 GHz · A76 cores 2.4 GHz · Qwen3.5 4B W4A8 · [raw numbers](service-latency.json)

The service was waiting for sleeping CPU cores. An NPU job ends, an interrupt fires, and a core in deep idle needs time to wake up. A request submits about 70,000 jobs, so the delay adds up. The worker now asks the kernel for a wakeup latency of at most 100 us while it generates. Three prefill settings then remove copies and move the 8-bit layers of a full 128-token block to the NPU. [Service settings](../service/README.md)

I sent six everyday requests and one fixed request (512 input tokens, 129 output tokens) through the HTTP service, one configuration per boot. Total time in seconds, median across boots:

| Request | Output tokens | Before | Latency | Latency + prefill (default) | Default + one draft token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short question, Italian | 126 | 19.16 | 16.15 | 16.03 | 15.28 |
| Summary, Italian | 128 | 23.71 | 20.30 | 19.36 | 18.88 |
| Summary, English | 128 | 22.70 | 19.40 | 18.58 | 17.67 |
| Shell command | 35 | 6.09 | 5.18 | 5.02 | 4.70 |
| JSON extraction | 50 | 8.45 | 7.16 | 7.04 | 6.27 |
| Python function | 128 | 19.29 | 16.29 | 16.17 | 14.06 |
| **Six requests, sum of the medians** | | **99.4** | **84.5** | **82.2** | **76.9** |
| Fixed 512 + 129 | 129 | 24.48 | 21.01 | 19.88 | 16.90 |
| Boots | | 2 | 3 | 4 | 2 |

| Fixed 512 + 129 | Before | Latency | Default | Default + draft |
| --- | ---: | ---: | ---: | ---: |
| First text, s | 5.61 | 5.06 | 3.97 | 4.28 |
| Milliseconds per token after it | 147.2 | 124.5 | 124.3 | 98.5 |

The first text of the Italian summary went from 5.10 to 3.63 s.

**Output.** Every request in all 13 boots produced the same token IDs as before the change. This includes the draft runs.

**Draft token.** It saves about 7% on the six requests, uses about 3 GiB more memory and depends on the text: 25 of 25 proposals were accepted on JSON and 51 of 76 on the Italian summary. The fixed request accepts all of them, so it overstates the gain. I leave the option off.

**Pauses.** Four of the 13 boots contain one or two requests that took 0.9 to 4.5 s longer than the same request in another boot. The tokens are identical. I have not found the cause. The medians hide most of these pauses. The columns with two boots do not: the draft time for JSON extraction would be 5.82 s without one. The JSON file keeps every value.

**Token table.** The engine maps the 1.3 GB table of token embeddings from disk. In my boots it was already in memory. On a cold start from a microSD card, the first 512-token prompt waited about 2 s for it: first text after 6.0 s instead of 4.0. The launcher now reads the table once before it starts the engine. With that, the first request after a cold start showed its first text after 3.9 s.

## Check of the public guide

On 25 December I followed the README from the session tool on, with a server built from the published sources, one session per weight set. I did not repeat the kernel build or the download. Both sessions gave the reference text on the fixed request and left the board at 200 MHz with its usual CPU settings. [Raw numbers](service-guide-check.json)

| Weights | Fixed 512 + 129 request, s | First text, first request | First text, later requests |
| --- | ---: | ---: | ---: |
| happyme531 | 19.69 | 3.90 | 3.90 |
| Recalibrated, before the launcher read the token table | 19.72–21.75 | 6.02 | 3.95 |

I also started a second session while the first one ran, and dropped the SSH connection during loading. The tool refused the second start, and after the dropped connection it restored the board within two seconds.

## Limits

One board, one ambient temperature, each everyday request once per boot. The service listens after about two minutes, or two and a half on a cold start: it loads the model and then checks the first NPU results against the CPU.

The [recalibrated weights](w4a8-recalibration.md) run at the same speed. In their one timing boot the fixed request took 19.90 s, with the same 129 token IDs.
