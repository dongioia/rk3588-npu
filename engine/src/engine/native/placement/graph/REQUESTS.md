# Reusing paired GGUF weights across requests

I compared three paths in a private build of the full CPU graph.
C leaves the graph alone. S packs each eligible pair once in host
memory and copies it to a shared Vulkan slot on every decode step.
R packs the pair directly into its own mapped Vulkan buffer region
on first use. I recorded a command per region. Each pair still
needs one submission and one fence wait. On this RK3588, resident
means that I reuse the allocation in shared DRAM. I cannot tell
which bytes stay in the GPU cache.

I keyed the regions by both weight addresses. This backend handles
one immutable mapped model and one request at a time. I keep the
staged and resident copies together for the comparison. A run with
only the resident path skips the host staging vectors. The GGUF
remains mapped for CPU recovery. I leave the rest of the graph,
including prefill, on the four A76s. The last layer can receive a
single row even during prefill, so I install the hook only after
the prompt. I discarded two initial lxask trials when the dispatch
count failed the decode check.

## Reproduction and scope

I used one ROCK 5B+, S104-P, CPUs 4–7 at 2.4 GHz and Mali-G610
at 1 GHz with Rocket unloaded. Follow the [build steps](README.md#reproduction)
in a clean directory. Append a third argument to the session command.
For lxask pass the private single-line system prompt with SHA-256
616e1e8d35d6743ee29a842315b1141b78e334c12d221fd273f3baab736edea9.
For the other files pass a dash. I used the [request loop](requests.inc)
with a 2,048-token context, batches of up to 128, two texts, greedy
sampling and no prefix reuse. I used the lxask repetition penalty
and stopped on end of generation. Other tests stop at that marker
or 17 choices including the first choice from prefill.

Before timing I ran each path on both texts and compared every
finite FP32 output vector byte for byte with C. I also checked
every chosen ID and the rendered answer. I repeated these checks
after each timed request. I rotated the order across three rounds
and reversed it for the second text. On GPU paths I rejected the
first completed dispatch on a further request (F), let GGML
recompute both outputs and checked that the next request (T) stayed
on CPU. This tests recovery after a fence, not a GPU hang.

Prefill and generation time cover llama_decode calls. The full
request starts before clearing the context and includes tokenization,
sampling, saving logits and rendering. It excludes model load,
initial packing, comparison and network time. I measured process CPU
time across threads and monotonic elapsed time. CPU seconds can
exceed wall seconds. A change in prefill here reflects run variation.
I did not measure energy or isolate individual CPU operations.

Run python3 analyze_requests.py for means and sample standard
deviations by text. After each enter line, verified lists text,
path, round (zero for checks), input length, decode steps, vocabulary,
GPU and paired CPU visits, bytes packed into resident slots, bytes
copied to the staging slot, then wall and CPU nanoseconds each in
prefill, decode and whole-request order. The records contain counts
and timings. The executable checks the private outputs in memory.

## Can I run lxask entirely on Rocket?

I cannot do that with the current exact backend. In my
[previous Rocket test](../../lxask/PAIRED.md) I used all three
cores without Mali for 4,608 of 8,960 up channels in blocks 0, 13
and 26. With K512 in both phases I got 13.712 decode steps/s and
1,808.76 ms per request. The matched CPU run gave 16.801 and
1,708.80 ms. These are separate tests with a different prompt
setup. They do not measure an NPU-only model.

The A76s still applied scales and minima, ran the other channels
and layers, attention, normalization and the [tied Q6_K output](../../lxask/README.md).
Even if I moved all 28 gate and up pairs to the simple K32 integer
path, returning one INT32 per group would produce
28 × 2 × 8,960 × (1,536 / 32) × 4 bytes, or 91.875 MiB per
decode step before reduction. This is an estimate for that layout.
K512 reduces the output count but repeats each activation eight
times. I would need exact reductions and coverage of the remaining
operators before I could test a complete Rocket graph.

## Mixed Inkling projections

For the ISTA IQ3_S file I used the label ista-mixed. The original
ista label still selects CPU pairing. The expert quantization in
the file name does not identify the Q and gate matrix formats.
Those matrices use Q4_K, Q5_K, Q6_K and IQ4_XS. I send both
projections together only when both accept the same Q8_K input.

I made a temporary copy of each 256-weight block, set its scales
to one and its minima to zero, then used the pinned GGML decoder
to recover the integer codes. I check that each value fits a signed
byte exactly. I store 64 packed words and 16 scale and minimum
words per block, with consecutive columns next to each other.
The shader returns the integer dot and minimum correction per
block. The largest conservative absolute dot bound is
256 × 128 × 128 × 128, within INT32.

I keep two FP32 factors per block on the host. The final reduction
follows the A76 dot functions in this build. Q4_K subtracts the
minimum term from the accumulator before adding the scaled dot
with a second fused operation. Q5_K rounds the minimum product,
subtracts it in a fused operation with the dot, then adds the
result to the accumulator. Q6_K and IQ4_XS use one fused addition
per block. Changing the compiler or the reference kernels calls
for a fresh identity check. I did not move the routed experts.
