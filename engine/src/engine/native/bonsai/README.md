# Resident Ternary Bonsai on Cortex-A76

[T5.40b · Joint decode on 27B](runtime/WIDE.md)

[T5.39 · QKV and attention gate](runtime/RECURRENT.md)

[T5.38 · Paired gate and up during decode](runtime/GROUP.md)

[T5.37 · Single-token Mali decode](runtime/SINGLE.md)

[T5.36 · Resident command, Rust API and CPU recovery](runtime/README.md)

[T5.34 · Packed prefill and decode, Vulkan and Rocket comparisons](PANELS.md)

## Earlier prefill experiments

I use a private build of the llama.cpp CPU backend to test a Q2_0
kernel. The graph, tokenizer and state still come from llama.cpp.
This is a kernel integration experiment, not a standalone graph.

## 9B results

| Resident path | Prefill ms | Decode ms | Decode steps/s | Combined ms |
| --- | ---: | ---: | ---: | ---: |
| Stock llama.cpp | 16,565.70 | 5,170.87 | 3.094 | 21,736.57 |
| Private build, switch off | 16,626.95 | 5,188.71 | 3.084 | 21,815.66 |
| New prefill, stock decode | 10,365.85 | 5,188.09 | 3.084 | 15,553.94 |

[Phase split](phase9.txt) reduced combined forward time by 28.44%
against stock. Prefill took 37.43% less time. Decode took 0.33% longer.
Peak process RSS reached 2,756 MiB. In the [earlier run](both9.txt)
using the new kernel for both phases, decode took 3.64% longer than
its own stock control. That is why I switched back after prefill.

Both prompts matched the 248,320-element logit vectors at all 17
positions for each policy. Across the four H runs this checks
16,885,760 floats. The A76 clusters sampled at 2.4 GHz with 123
stock and 335 private clock samples. Neither GPU nor NPU ran inference.

## 27B screening run

| Resident path | Prefill ms | Decode ms | Decode steps/s | Combined ms |
| --- | ---: | ---: | ---: | ---: |
| Stock llama.cpp | 58,634.15 | 16,513.10 | 0.969 | 75,147.25 |
| New prefill, stock decode | 36,154.15 | 16,529.60 | 0.968 | 52,683.75 |

[27B measurements](phase27.txt) cover one stock and one H request
per prompt, with the same 64 input tokens and 16 decode steps per
request. The change in prefill time was -38.34% and
the change in combined time was -29.89%. Each H
request matched all 17 logit vectors. Peak process RSS reached
7,758 MiB. I checked 423 stock and 333 H
frequency samples. I verified the file digest before loading it.
For this shorter screen I used the same bench.cpp with the order line
set to `string order=write?"S":"H";`. There was no C run on 27B.
The regular script below also runs C and repeats H.

## How I split the work

Each 64-weight block uses four two-bit codes per byte. I unpack one
block into registers, subtract one from each code and reuse it across
four prompt rows. I keep two Q8_0 activation scales, four SDOT lanes
and the reference reduction order. I do not make a model-sized INT8
copy. The original dot function handles generation. A test-only switch
changes policy after the prefill graph completes. This switch assumes
one active session and must not be shared by concurrent requests.

## Reproduction

Use a fresh private work directory on RK3588 and the
[pinned GGML build](../inkling/README.md) with its Ninja commands and
compile database. K names the parent of src and build. Copy bench.cpp,
adapt.py, ternary.inc, a76.py and run.sh here with the two
[Porto](../inkling/porto.txt) and [Queue](../inkling/queue.txt)
files. Pass the absolute path of the [base Q2_0 model](../../../../../conversion/bonsai.md).
Use the board guard and temperature, memory and clock checks separately.

```sh
export K
taskset -c 4-7 bash run.sh "$model" > timings.txt
python3 summarize.py timings.txt
```

The script compiles a private shared object in the working directory.
It loads the original libraries first to create a fresh logit oracle,
then runs both policies with one resident model in the second process.
The two inputs use 64 tokens without a chat template and 16 single-token
forward calls. I compare every float of the last prefill logit vector
and each subsequent vector plus every greedy choice. Timings cover
forward calls only. They exclude loading, token selection, reference
checks and clearing state. S is stock, C disables the new path and H
enables it only during prefill. The older T control used it in both
phases. One stock run per input and two paired repetitions are enough
for screening only. No automatic production default changes here.
