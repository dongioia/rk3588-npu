# Adaptive Inkling expert execution on RK3588

I added an optional execution path to the native Inkling session. It runs
the full text model with the pinned Unsloth UD-IQ3_XXS GGUF. The
[IQ3_XXS selector and grouped NVFP4 projection](GROUPED.md) handle
127 and 128 tokens. Single-token decode keeps
the GGML kernels with [updated single-token scheduling](GENERATION.md).
The default build and resident Qwen service remain unchanged.

## Resource selection

At each eligible operation I count the actual routes for all 128 experts.
I keep the original IDs for probabilities and down projection. In a copy
for the pinned GGML CPU operation I mark only the assigned slots with -1.
This skips those dot products in GGML. The worker team fills the assigned
slots before activation. It takes batches of 32 columns from a common
queue, so faster cores can take more work. This is a partition of CPU
work, without a second thread pool.

| Route | Selection |
| --- | --- |
| Standard GGML | Fewer than four rows |
| ARM SDOT, temporary | At least four rows on a miss with no cache admission |
| ARM SDOT, retained | At least four rows on a hit, or an admitted miss with at least four rows |

The thresholds are tuning choices. I excluded the Mali and Rocket paths
from this live selector because the [three-expert experiment](TRIAD.md)
did not beat prepared ARM. There is no live accelerator dispatch in
these figures. Experiments on larger operations would need their own
latency measurements and numerical checks.

For a temporary projection I unpack four output channels directly into
a worker-local panel and consume it before moving on. I use a lookup
table for the signed IQ3 codebook. I quantize each selected input token
once per operation with GGML Q8_K, reuse it across experts and preserve
the scales, even/odd accumulation order and final external factor.
The last group of up to four rows writes only valid slots.

## Cache lifetime and budget

I took the idea of tracking demand separately from residency from
[JustVugg's Colibri](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwen36_cache_policy.h)
([Apache 2.0](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/LICENSE)).
I wrote this implementation independently.

Each session owns a directory keyed by physical layer and expert in
its immutable mapping. Counts measure requested rows, including bypasses.
Every 32 eligible operations I halve the counts. I admit repeated
demand with a score of at least 32. If full, the new score must exceed
125% of the weakest unpinned score. All hits for the current operation
are pinned before admission. Only one worker changes the directory.
Allocation failure for a packed slot falls back to temporary execution.

Each retained expert takes 6,054,912 bytes. A 256 MiB budget fits 44
slots or 266,416,128 bytes. The budget covers packed payloads only.
Directory metadata, activation scratch, stack panels, the KV state,
the model mapping and GGML buffers are separate. Cache entries survive
a session reset. Reconfiguration or session destruction releases them.

## Use and verification

Enable Cargo feature `inkling-adaptive` in the parent engine or
`adaptive` in this crate. Use an AArch64 target with dot-product support
and the pinned GGML headers, including ggml-common.h. Before the first
token or after reset call `session.set_expert_cache(256)?`. A 1 MiB
budget selects temporary execution because no whole slot fits. Zero
disables the selector. The upper limit is 512 MiB. The optional fourth
argument to inkling-bench sets the same budget.

Under the board guard set INKLING_GGML as in [the CPU check](README.md)
and run `bash verify_adaptive.sh MODEL INPUT NEW_DIRECTORY`. Use the
original pinned input of 256 token IDs. Prompt A starts at position 0,
B at 126. They are two windows of one sequence, with two prompt tokens
in common by position. These checks do not constitute a corpus study.

The script first compares 48 states and all 200,058 logits for prefill
and two teacher-forced steps against the independent CPU graph for
each window. The timed phase disables tracing and resets the KV state
before each request. It compares all 17 logit vectors for every repeat
against the first GGML run of that window. Timing includes graph
execution and cache population, excludes model opening, greedy
selection, external comparisons and trace I/O. It measures 128 prompt
tokens followed by 16 one-token forward calls. The OS page cache is warm.

In the [raw records](adaptive_results.json), x and y are correctness
checks. Lowercase a and b are GGML controls, u and v use only temporary
panels, and uppercase A and B share one cache, initially empty. Each
case uses cores 0–7 for the large MoE phases and the existing four-worker
policy elsewhere. I used the same compiler options for every timed mode.

## Historical T5.12 results on 18 December 2026

These runs used the previous four-thread decode policy at d7bc515.
See [T5.13](SCHEDULE.md) for phase scheduling and [T5.14](GROUPED.md) for current results.

Median seconds per phase and per complete request. Each total is the
median of paired sums. The last column is the generation rate.

| Window | Execution | Runs | Prefill s | Decode s | Total s | Decode tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | GGML | 3 | 24.030 | 5.254 | 29.283 | 3.045 |
| A | Temporary ARM | 2 | 19.178 | 5.254 | 24.432 | 3.045 |
| A | Adaptive 256 MiB | 3 | 19.139 | 5.253 | 24.393 | 3.046 |
| B | GGML | 3 | 24.192 | 5.255 | 29.444 | 3.045 |
| B | Temporary ARM | 2 | 19.128 | 5.252 | 24.380 | 3.046 |
| B | Adaptive 256 MiB | 3 | 19.054 | 5.256 | 24.306 | 3.044 |

The packed cache changes median prefill by less than 1% relative to
temporary execution in each window. With only two temporary runs
per window I would not infer a reliable incremental benefit. Most of
the gain over GGML survives with no packed weights retained. For this
workload I would start with a 1 MiB budget and keep the larger cache
optional. Both control paths bypass the retained cache during timing.
In the comparison process the allocated slots remain live between
requests, including the control requests. The temporary mode uses a
separate zero-slot selector.

The two trace checks matched all 288 intermediate states and 1,200,348
logits. Every repeat matched its window’s GGML run byte for byte at
all 17 steps, including greedy continuation. The Rust check also
matched all 294 files for 8 and 128 tokens on A, and the 17 greedy
token IDs matched the pinned digest. These results cover the two
windows and this checkpoint only.
