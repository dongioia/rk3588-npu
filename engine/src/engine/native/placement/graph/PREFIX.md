# lxask prefix reuse on Cortex-A76

I reused the first 91 token IDs of the date and disk prompts. That
left 8 and 11 rows for prefill. I kept the original Q4_K_M weights,
attention setting and sampler. I never executed the generated text.

## Results on 20 December 2026

I completed both requests in under one second on every measured hit.
The first request still has to fill the cache. Over the two questions
the mean fell from 3.585 to 0.715 seconds. CPU time fell from 14.242
to 2.808 core-seconds. Utilization during a request was still high,
397.2% fresh and 392.7% on hits, where 100% is one core. The saving
came from evaluating fewer rows. Decode stayed near 18.3 tokens/s.

| Question | Path | New rows | First choice ms | Prefill ms | Decode ms | Total ms | Min–max ms | CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Date | Fresh | 99 | 3148.2 | 3144.8 | 325.9 | 3480.6 | 3479.0–3483.3 | 13.830 |
| Date | Hit | 8 | 277.6 | 276.4 | 326.9 | 611.1 | 610.2–611.7 | 2.400 |
| Disk | Fresh | 102 | 3243.3 | 3239.9 | 437.9 | 3690.4 | 3688.2–3693.6 | 14.654 |
| Disk | Hit | 11 | 372.0 | 370.8 | 437.9 | 819.0 | 816.4–821.4 | 3.216 |

I used four rounds with the question order reversed every round.
Fresh went first in rounds 1 and 4. I seeded each hit pair with
the opposite question. I excluded those seeds from the means.
Nearest-rank p95 equals the maximum for each four-run group.
I kept this option experimental. I need more pairs to change defaults.

### Cold start, misses and independent questions

Backend, model and context initialization took 329 ms with mmap.
I did not flush the filesystem cache. The first date request took
3.472 s. A normal request populates the entry without an extra
model pass, so the first hit already covers setup in this sample.
Peak process RSS reached 1199.5 MiB including the verifier. I did
not isolate incremental KV memory from process RSS.

I changed the system message by one space and observed zero reused
IDs in both directions. The requests took 3.508 and 3.685 s.
Clearing KV storage under a live entry and starting a new cache
session on the same context also forced full evaluation (3.479 and
3.485 s). A repeated disk question kept 100 IDs and took 539 ms.
A shorter date prompt kept 90 IDs and took 550 ms.

I also checked two independent 98-token questions in both directions.
I measured one pair per question after qualification, with 90 reused
IDs and identical output lengths within each pair.

| Question | Path | First choice ms | Prefill ms | Decode ms | Decode tok/s | Total ms | CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Working directory | Fresh | 3116 | 3113 | 326 | 18.40 | 3449 | 13.705 |
| Working directory | Hit | 277 | 276 | 326 | 18.41 | 610 | 2.397 |
| List files | Fresh | 3116 | 3112 | 547 | 18.29 | 3674 | 14.580 |
| List files | Hit | 277 | 276 | 543 | 18.43 | 832 | 3.263 |

In the [raw counters](prefix.txt) C means clear and P requests reuse.
Question numbers 0–5 follow the [harness](requests.inc).
Round zero covers qualification, misses and seeds. I timed the
request from tokenization through rendering and saving the entry.
The timer includes sampler setup, KV maintenance and copying logits.
I compared results outside that interval. Prefill and decode cover
model calls. CPU times include every process thread.

## Why the first version failed

I got the same IDs but different FP32 logits on the date question.
I cleared the cache and evaluated the same 99 IDs in two batches
of 91 and 8. This gave the exact logits of the cache hit, including
the difference from the original single batch.

In the pinned GGML CPU backend, [Flash Attention](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/ops.cpp#L9689)
selects the tiled path at [64 query rows](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/common.h#L9).
I kept that path for short suffixes in a [private build](adapt.py).
The original type and SIMD checks still apply. The switch is active
only during the suffix call. I kept at least two rows to avoid
single-token dispatch and limited reuse to prompts of 64–128 tokens.
All comparisons use the original unsplit prompt as the reference.

## Session rules

The [cache](prefix.hpp) uses sequence zero in the existing 56 MiB
CPU KV buffer. It stores a copy of the previous prompt IDs and
system string. I compare the token IDs, check the occupied range and
remove the stale suffix including generated tokens. An empty cache,
a system change, an unsupported length or a failed trim sends the
full prompt to CPU. I discard the old entry before prefill.

I use one private process with serialized requests. The attention
switch is process-wide. The model, adapter, template and execution
settings stay fixed for the session. Start a fresh session on any
change or user switch. I have not qualified concurrent contexts.

## Reproduction

I used the [same build inputs and model](REQUESTS.md) on a ROCK 5B+
running S104-P. Rocket was unloaded. The four A76s ran at 2.4 GHz.
I left GPU clocks at 1 GHz and sent no work to Mali. I used context
2048, batch and microbatch 128, four threads and automatic attention,
which selected Flash Attention. I disabled extra weight buffers.
I used greedy sampling with a 64-token repetition window and penalty
1.1. I compared the finite FP32 logits for every choice, token IDs
through EOS and rendered bytes. The harness stops on a mismatch.

Follow the [private build instructions](README.md#reproduction).
In a clean directory, use the following build and guarded run.
The system prompt is private. Its digest is in the request protocol.
Changing it changes the token counts and requires a fresh check.

    bash "$src/build.sh" prefix
    export OMP_NUM_THREADS=4 MESA_SHADER_CACHE_DISABLE=true
    taskset -c 4-7 python3 -IB "$sampler" native.freq env LD_PRELOAD="$PWD/libggml-cpu.so.1" ./session "$model" lxask "$system_file" prefix

I use a separate library. The generator checks the original GGML
source digest. I kept the [upstream credits and license](../../inkling/NOTICE).
