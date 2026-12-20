# Two projections in one single-token graph step

See the [complete requests](REQUESTS.md) for the resident version.
I describe the earlier staged checks below. The two-argument
command now uses resident weights for supported pairs.

I tested a private GGML CPU backend with the [paired kernels](../transfer/README.md).
I kept the regular graph available. I installed the hook only for
the joint and recovery runs. I did not change the HTTP service or
replace the installed model files.

All 4,250,320 FP32 logits in normal paired execution matched.
I counted the recovery requests separately.

| File | Logits per vector | GPU pairs per step | CPU pairs per step |
| --- | ---: | ---: | ---: |
| lxask | 151,936 | 28 | 0 |
| qwen | 248,320 | 56 | 0 |
| gemma | 262,208 | 34 | 0 |
| unsloth | 200,058 | 30 | 6 |
| ista | 200,058 | 0 | 48 |

I used lxask Round 4 Q4_K_M, Qwen3.5-4B and Gemma 3 4B IT
in Q8_0, and the Unsloth UD-IQ3_XXS and ISTA IQ3_S variants of
Inkling 2 Mini. I grouped FFN gate and up on lxask and Gemma.
On Qwen I also grouped QKV with the attention gate. Inkling
shares Q and gate inputs. Repeated layers can visit the same
weights more than once per step. On ISTA I kept the original
CPU dot functions and shared activation packing.

I discarded the first Qwen run after a system swap-out event.
I released clean file cache pages from completed tests, checked
the board state and repeated Qwen under the same guard. I saw
no further swap-out in the accepted runs. Run analyze.py to
check the records and print the counts.

## Selection

I require two contiguous matrix products with the same one-row
FP32 input tensor in the same graph. I check both output shapes,
weight types and activation formats. Each worker tracks the next
consumer independently. I keep the second result in private
storage and copy it at the original node before applying its scale.
The first worker handles the paired projection. The remaining
workers join at the graph barrier.

I use one Vulkan dispatch for a Q8_0 pair with 2,304 or 2,560
inputs. For a 1,536-input Q4_K pair I keep the final fused
multiply-adds on A76. When a pair has different weight formats
but the same activation format I can quantize once and call both
original CPU dot functions. I leave other nodes alone. I cache
packed banks on the host and copy a bank into the mapped queue
on each call. That staging cost remains open.

## Checks

I used one ROCK 5B+ with S104-P, A76 cores 4–7 at 2.4 GHz,
Mali-G610 at 1 GHz and Rocket unloaded. I ran the full text
graph from token 31 and again from token 111. I cleared state,
ran one input token and fed the greedy choice back for one step.
I compared both finite FP32 logit vectors byte for byte against
the same graph with the hook disabled. I used four threads,
a 2,048-token context and the original mapped GGUF weights.

In [the records](records.txt), each verified line gives model,
seed, mode, logit count, GPU dispatches and CPU pairs for the
two steps together. Mode 0 is the reference and mode 1 enables
pairing. Mode 2 rejects the first completed GPU submission.
The original CPU path handles both outputs and mode 3 checks
that the next request also stays on CPU. I use modes 2 and 3
only where mode 1 exercised the GPU.

These checks cover two short sequences per model. I did not
time them or test long contexts. The Q8_0 graphs are separate
from the [W4 and W8 kernel tests](../rows/README.md).

## Reproduction

Use the [pinned GGML build](../../inkling/README.md) and
[license notice](../../inkling/NOTICE). Export K pointing to
its parent directory with src and build. Set src to this
directory and sampler to bonsai/a76.py. Run build.sh from a
fresh private directory. The generator checks the CPU source
digest and links a separate library. Under the external guard
run one file per process, pinned to cores 4–7.

    export MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    taskset -c 4-7 python3 -IB "$sampler" native.freq env LD_PRELOAD="$PWD/libggml-cpu.so.1" ./session "$model" "$label"

The original weights, binary and prompts stay private.
