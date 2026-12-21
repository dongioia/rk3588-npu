# Single-token Q8_0 on three small dense models

I used one ROCK 5B+ and the [T5.46 harness](STREAM.md). I pinned four A76s at 2.4 GHz and Mali at 1 GHz on S104-P with Rocket unloaded. I ran Chart and Garden with an empty context, then 16 greedy decode steps per request. I checked every FP32 logit in 17 vectors, token ID and text byte against the stock GGML path in the same build. I rejected the first completed GPU output in mode 4 and checked CPU recovery on that request and the next (5). The harness requires the expected job and upload counts. The service defaults stay unchanged.

I used three rounds per text, rotating the starting mode and reversing the order on the other text. I excluded qualification, recovery, load and packing. The request timer includes context reset, tokenization, prefill, generation, sampling and copying logits. Decode covers only the single-token graph calls. I divide total tokens by total wall time. CPU is process time across threads, with 100% for one core. [Results](small.csv) include median and range of six paired changes in decode time, median CPU change and number of faster runs. Negative changes save time.

| Mode | Work during generation |
| --- | --- |
| 0 | GGML reference |
| 1 | I quantize the shared gate/up input once and split both outputs across four A76s using GGML dots. |
| 2 | Four ARM outputs at a time on eligible Q8_0 products, with the original chunk setting |
| 7 | As 1, with panels of four 32-byte blocks plus four FP32 scales (144 bytes) |
| 3 | Mali takes half the columns in each pair. Four A76s compute the rest. |
| 6 | Same half. One thread waits on the fence and three compute. |
| 8 | Mali takes a quarter. Three A76s compute the rest. |

I padded only the GPU storage to multiples of eight blocks. I kept each scale and the four integer lanes. Modes 3 and 6 reuse one bank. On 360M, mode 1 won six pairs. On 135M it won two and on Qwen three. Mode 8 saves CPU time on 360M and Qwen at a cost in latency. I would test longer streams before switching defaults.

## Rocket

I used the first single-token activation after each prompt and the first 1,152 columns of layer zero gate. I packed weights once per shape. Each group of 32 needs four masked rows to preserve the GGML dot lanes. I compared every INT32 partial with A76 SDOT and every FP32 output with GGML. I excluded the first check per input. The [eight samples per model](rocket_small.txt) include activation preparation, provider and ordered ARM reduction. [Microseconds](rocket_small.csv) compare this slice with the average **whole** gate/up pair across layers in two separately instrumented ARM requests. This screen cannot predict overlap or full graph NPU throughput.

I rejected the first cycle because I budgeted three tasks per group. I repeated qualification with six per group and required both the submission ledger and IRQ count to match. I used three Rocket cores at 1 GHz and checked the return to S104-P.

| File | ARM pair µs | Rocket slice µs | Slice CPU µs |
| --- | ---: | ---: | ---: |
| 135M | 94.67 | 891.43 | 501.96 |
| 360M | 257.16 | 1637.25 | 750.28 |
| Qwen 0.5B | 452.36 | 1524.21 | 704.56 |

I counted 90 batches and 4,560 tasks over 30 calls. Each NPU core delivered 1,520 interrupts. I checked another 151 interrupts during qualification. The guard sampled the A76 clock once during this short probe. I cannot resolve changes within a call. Even the shortest slice took longer than the corresponding mean ARM pair. I kept Rocket out of these single-token graphs. I repeated the stock boot check after the guard flagged suppressed audit messages before auditd started.

## Whole pairs and static scheduling

I repeated modes 0, 1 and 3 in a new build alongside two changes. Mode 9 sends both projections in one dispatch per layer. One A76 waits for completion and the other three meet it at a pthread barrier. Mode 10 keeps GGML's original dot and gives each thread a fixed contiguous range of rows on eligible single-token Q8_0 products. I forced recovery on the whole pair this time. I used the same two prompts, three paired rounds, clock targets and identity checks. I kept the reference from each build separate.

I used [this patch](whole.patch) in a fresh scratch copy before running the build below. Apply it from the scratch root with `patch -d placement/graph -p1 < placement/graph/whole.patch`. I checked the patched files against the measured sources. For the [second table](whole/small.csv) run the patched small_report.py beside the second [135M](whole/smol135.txt), [360M](whole/smol360.txt) and [Qwen](whole/qwen05.txt) logs. I measured CPU ms/token as well as utilization. A slower stream can show lower utilization and still consume more CPU time per token.

## Reproduction

I started from GGML 7b923e60af99239b876f33c192b736623ab573cf. I used these GGUF SHA-256 values in table order.

    SmolLM2 135M          c4a3dd037301b6ecea31d6da37f5cd793ead920dd5ddfe6d589294628d6ce66a
    SmolLM2 360M Instruct fcb111da119fa42ab856d491088a844b290579e9810bd0792252297d8c6cd7a8
    Qwen2.5 0.5B Instruct ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e

I set N to the absolute native source directory, K to the directory containing src and build, and MODEL to the matching GGUF. I used a fresh scratch directory outside Git. The generator edits that copy. I selected smol135, smol360 or qwen05 as the label.

    cp -R "$N/placement" "$N/inkling" "$N/lxask" .
    cp "$N/bonsai/a76.py" .
    export K MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    python3 -IB placement/graph/small.py
    bash placement/graph/stream.sh
    taskset -c 4-7 python3 -IB placement/graph/arm_watch.py fresh.freq env LD_PRELOAD="$PWD/libggml-cpu.so.1" ./stream "$MODEL" smol135 unused

For the isolated probe I set PAIR to that build directory, E to the engine tree, R to its third_party/rocket-userspace and D to the matching W8 build. I copied small_rocket.sh, small_capture.cpp, small_planes.py, small_rocket.cpp and ../../inkling/one_planes.py into a separate directory. I ran bash small_rocket.sh and used LD_PRELOAD="$PAIR/libggml-cpu.so.1" ./capture "$MODEL" 576.bin (960.bin and 896.bin for the others). I ran ./probe host . first. I reserved ./probe rocket . for the guarded diagnostic boot. I kept weights and activations private.

I retained the enter, tiles and stream records plus identity and complete in [135M](smol135.txt), [360M](smol360.txt) and [Qwen](qwen05.txt). Run python3 small_report.py and python3 rocket_report.py here to regenerate the two tables. I used Codex for implementation and verification.
