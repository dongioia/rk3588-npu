# Inkling 2 Mini on RK3588, CPU reference

I used one ROCK 5B+ running S104-P with Rocket unloaded and models on
SD. I pinned the [sources and model hashes](../components.yaml).
I used llama.cpp v1.2.0 as a CPU reference, with four Cortex-A76 cores
in performance mode and one sequence. The dedicated engine has yet
to implement the looped graph or the mixed GGUF formats.

## Initial stop and protocol change

Before any scored run the default ARM loader requested a 4,532.74 MiB
CPU_REPACK buffer on ISTA. The system-wide swap-out count rose from
zero to 2,229 pages at the stop sample, with 19,987,060 KiB available.
The guard terminated the process before any token. This counter does
not identify which workload caused the writes. I excluded this attempt,
disabled extra weight buffers for both files and retained all stop limits.
This comparison describes that memory-saving configuration only.

## Protocol

I loaded one GGUF in a fresh process with mmap and no GPU layers.
Before opening it I requested POSIX_FADV_DONTNEED for that file only.
A successful request does not guarantee a cold cache. I recorded opening
time separately. I allocated 2,048 positions and then 4,096 positions
in the same process, clearing sequence state between runs. Each context
ran twice. Only the very first run includes first access to the weights.

I tokenized the raw WikiText-2 test split without special tokens or chat
formatting. The first 128 IDs form the prompt. Prompt time includes
choosing the first greedy token. Throughput covers 16 subsequent single
token calls, each including argmax. I did not stop on EOS. The fault
count covers prompt and decode. The process peak RSS is cumulative and
includes mapped pages. It is not a measurement of private allocations.

For a separate teacher-forced check I cleared state and scored targets
128 through 255 inclusive from their true prefixes. Perplexity is
exp(total negative log likelihood / 128). Top-1 counts matches with
the actual text. All repetitions use the same positions. This is a
short smoke test. It cannot establish full-context memory, reasoning
quality or sustained throughput under concurrent application load.

I monitored the system once a second with a 5 GiB MemAvailable floor,
an 80 °C stop and no new swap-out. The inference cgroup had a 16 GiB
memory ceiling and swap disabled. I used no speculative model or vision
projector. The first context after opening a new model can be strongly
affected by storage and background activity.

## Reproduce

From this directory set K to the extracted llama.cpp source, MODEL
and CORPUS to absolute paths and use a separate empty run directory per
model. Check the input hashes against the [measurements](inkling_cpu.json).
The raw output contains token IDs. Keep it local.

```sh
set -eu
export RUN=run1  # choose a new directory per model
cmake -S "$K" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build --target llama -j4
g++ -std=c++17 -Wall -Wextra -O3 -I"$K/include" -I"$K/ggml/include" \
  inkling_probe.cpp -L"$PWD/build/bin" -Wl,-rpath,"$PWD/build/bin" \
  -lllama -o inkling_probe
mkdir "$RUN"
(cd "$RUN" && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 taskset -c 4-7 \
  ../inkling_probe "$MODEL" "$CORPUS" > data.log 2> errors.log)
sha256sum "$RUN/input.i32"
```

The example shows the probe alone. For the optional log reducer save
the process return code in exit, the SHA-256 hex alone in input.sha
and one line per sample in samples with monotonic seconds, maximum
temperature in millidegrees Celsius, available KiB and cumulative
pswpout. Run `python3 inkling_report.py RUN1 RUN2` with the actual
directory names. The reducer checks the token stream hash and vocabulary
size. Tokenizer equivalence beyond this text is untested.


## Measurements

| Model | Allocated positions | Pass | Prompt seconds | Decode tokens/s | Perplexity | Top-1 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ista | 2048 | 1 | 31.16 | 3.169 | 8.3008 | 60 |
| ista | 2048 | 2 | 31.24 | 3.158 | 8.3008 | 60 |
| ista | 4096 | 1 | 31.27 | 3.161 | 8.3008 | 60 |
| ista | 4096 | 2 | 31.25 | 3.154 | 8.3008 | 60 |
| unsloth | 2048 | 1 | 27.12 | 3.211 | 7.8985 | 63 |
| unsloth | 2048 | 2 | 27.18 | 3.225 | 7.8985 | 63 |
| unsloth | 4096 | 1 | 27.20 | 3.226 | 7.8985 | 63 |
| unsloth | 4096 | 2 | 27.18 | 3.219 | 7.8985 | 63 |

| Model | Open seconds | Peak process RSS GiB | Lowest system MemAvailable GiB | Max °C |
| --- | ---: | ---: | ---: | ---: |
| ista | 127.52 | 11.83 | 19.84 | 72.1 |
| unsloth | 131.49 | 12.05 | 19.88 | 72.1 |

Linux counts reclaimable file pages towards MemAvailable. Evicting hot
model pages may cause new SD reads. Do not equate this field with
headroom for other applications at unchanged speed. The KV buffers
were 384 MiB at 2,048 positions and 768 MiB at 4,096.

## Decision for the next experiment

I would use Unsloth UD-IQ3_XXS as the first CPU reference for the
looped graph and keep ISTA GSQ-RCO IQ3_S as a control. Across four
runs the mean time to the first token after loading was 27.17 s
versus 31.23 s (13.0% less). Pooled decode was 3.220
versus 3.161 tokens/s (64 steps divided by total decode time).
The 1.9% difference in decode is too small to drive the
choice here. Unsloth used 230 MiB more peak process RSS.

Both variants received byte-identical input IDs. Each reproduced its
own greedy output and scores across all four runs. Unsloth predicted
three more targets correctly. A single excerpt cannot establish
superiority across tasks. There were no major faults during timed
prompt and decode calls, and no new system swap-outs during either
valid inference run. A separate swap-out stop occurred while downloading
Unsloth. I released cached pages for the test files, resumed the
partial transfer and verified the complete SHA-256 before loading.

I would validate a broader prompt set and memory under application
load before adopting the model. The first operator check should separate
physical layer weights from logical pass state. Neither measured speed
nor quality can be transferred to a native W4/W8 conversion without
comparing the converted logits.
