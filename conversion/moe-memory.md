# Choosing a second MoE workload on RK3588

I compared text-only files on 18 December 2026. This is a feasibility
estimate. I subsequently ran [two Inkling variants on CPU](inkling-cpu.md).
Qwen4 remains untested on this board.

## Memory envelope

Linux reported 24,081,356 KiB total and at least 22,150,336 KiB available
in a short idle sample. The initial storage device is SD. I excluded
zram and did not add CMA to available memory. My starting policy reserves
5 GiB of available memory for other applications and 3 GiB for inference
overhead, including caches, scratch space, resident lookup pages and
accelerator buffers. This leaves 13.12 GiB for the primary file. These
allowances are hypotheses to check again under the usual desktop load.

I divide decimal GB by 1.073741824 and subtract the unrounded result
from 22150336 / 1048576 - 8. The last column is spare capacity after
both allowances. I count the entire first file but only the active
pages of any separate n-gram table in the runtime allowance. New packed
copies can invalidate this estimate.

| Model and publisher | Quant | Main GB | Extra GB on disk | Spare GiB |
| --- | --- | ---: | ---: | ---: |
| Inkling 2 Mini, ISTA | IQ3_S | 11.43 | 0 | +2.48 |
| Inkling 2 Mini, Unsloth | UD-IQ3_XXS | 11.66 | 0 | +2.26 |
| Inkling 2 Mini, Unsloth | UD-Q3_K_XL | 13.63 | 0 | +0.43 |
| Inkling 2 Mini, Unsloth | UD-IQ4_XS | 15.73 | 0 | -1.53 |
| Qwen4 35B A3B, ISTA | Q3_K | 16.61 | 21.76 | -2.35 |
| Qwen4 35B A3B, ISTA | Q3_K_XXS | 14.46 | 21.76 | -0.34 |
| Qwen4 35B A3B, Unsloth | UD-IQ2_S | 14.00 | 11.52 | +0.09 |
| Qwen4 35B A3B, Unsloth | UD-IQ2_XS | 13.00 | 11.52 | +1.02 |

I used the smaller Q8_0 lookup file for ISTA Qwen4 in the table.
ISTA evaluated with BF16 (40.96 GB). Even the smaller of those two
tables plus the main Q3_K file leaves about 9 GiB on this SD card.
The latency of cold lookups is unknown. A positive margin cannot
establish speed or freedom from paging.

## What I would implement first

I would compare the first two Inkling files at similar sizes on CPU.
ISTA reports task scores against the released model. Unsloth reports
token agreement against UD-Q8_K_XL. These numbers cannot rank the two.
Use one prompt set, matched tokenizer and template, identical reasoning
settings, one sequence, no vision or draft, 2,048 then 4,096 positions.
Measure cold and warm time to first token, generation speed, accuracy,
major faults, swap changes, minimum available memory and peak working set.
Stop below 5 GiB available or if inference needs swap. Repeat under
normal application load. Keep the existing Qwen3.5 control.

For Inkling I would share weights across three passes of layers 6–17
and index state by each of the 48 logical applications. A simple full
FP16 K/V allocation at 2,048 positions is 384 MiB
(48 × 2048 × 2 × 8 × 128 × 2 bytes). This omits other state.
Local windows may reduce it. Check the attention residuals, relative
positions, clipping, loop gates and expert routing against a CPU trace.
Start with expert selection and lookups on CPU. Test large grouped
projections on Rocket only when the packing cost is included.

Qwen4 could reuse some Gated DeltaNet and expert code, but also needs
sparse attention with an indexer, gated residuals and external n-gram
lookups. Active parameters alone do not predict latency. The installed
llama.cpp revision 5f436dd has qwen4exp and lacks an Inkling registration.
Verify a compatible reference build before fetching weights.

Neither family is registered in the dedicated engine. The symmetric
W4/W8 loader cannot consume the mixed GGUF blocks directly. Even four
bits per weight for 26.07 billion weights cost about 12.14 GiB before
scales and higher precision tensors. Keep one canonical packed copy
and bound the per-expert conversion cache. Validate conversion error
before treating any native encoding as equivalent to a published GGUF.

## Sources

- [Thinking Machines configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)
- [ISTA Inkling files and tensor choices](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- [Unsloth Inkling sizes and comparison](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- [Qwen architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [ISTA Qwen4 files and n-gram precision](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- [Unsloth Qwen4 files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main)
