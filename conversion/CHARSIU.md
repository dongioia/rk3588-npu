# What I took from Charsiu for RK3588

I reviewed [Jiaxing Hu's Charsiu, stable at 59849e6](https://github.com/gahingwoo/charsiu/tree/59849e6fa964af2a673d1732c39cc7d58191318d).
Hu's work on file-specific calibration and choosing quantization steps
inspired the optional search in matrix_codec.py. I wrote the implementation
and tests here independently. No Charsiu source, weights, step tables or
binaries are included. Charsiu identifies its code as GPL-2.0-or-later.
The repository's engine and conversion utilities retain their own licenses.

## What changes a decision here

| Area | Charsiu code I read | Decision for this project |
|---|---|---|
| Model coverage | [Graph selection](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/llama.c#L4931-L4935) includes Llama, Qwen2, Qwen3, Gemma3, Gemma4, Phi3 and SmolLM3. | Keep the input reader and W4/W8 codec independent of the model graph. Qwen3.5's recurrent blocks need their own state handling. A Qwen3 result does not cover them. |
| Weight selection | [Policy](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/llama.c#L4605-L4744) checks the source format and matching step data. [Scale fitting](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/npuquant.c#L1225-L1289) uses calibration statistics. | Compare scales per output row in an opt-in offline path. Keep C7 and the direct conversion unchanged by default. Never apply a table from a different model. |
| Scheduling | [RK3588 backend](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/npu3588.c#L15-L41) splits output channels, submits work to all selected cores before waiting and groups projections sharing input. | Our [bridge](../engine/src/kernels/src/gqa_bridge.cpp) already batches tasks. Trace shared inputs and barriers before changing it. Fewer submits alone do not prove lower end-to-end latency. |
| Arithmetic | [INT4 design notes](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/docs/rk3588-notes.md#L23-L41) credit happyme531's work. [Job construction](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/job_rk3588.c#L1-L14) credits Tomeu Vizoso and Mesa. | Retain our tested signed W4 tiler. The two-nibble treatment of A8 is shared prior work. Avoid duplicating an existing kernel. |
| Board qualification | [First-day script](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/tools/rk3588_day_one.sh#L143-L173) checks local CPU logits, NPU call counts and refused work. | Keep our IRQ deltas, G1 controls and FP32 comparison. For a new graph require an equivalent integer CPU reference plus accelerator coverage. FP32 remains a quality reference. |
| Hardware scope | The [RK3588 notes](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/docs/rk3588-notes.md) describe TaishanPi 4M. | The ROCK 5B+ uses the project kernel. No cross-board or stock-kernel claim follows from either board alone. |

## Scale selection experiment

The default step is max absolute weight divided by seven. The experimental
option searches nine evenly spaced fractions from one half through one.
For each row it keeps the candidate with the lowest squared reconstruction
error after rounding and saturation to the symmetric range from -7 to 7.
Ties keep the larger step. I give all coefficients equal weight. Hu's
activation-aware search solves a different objective.

Run from this directory after building pack.so as in [the conversion guide](README.md).

```sh
OPENBLAS_NUM_THREADS=1 python3 scale_probe.py pack.so "$SMOL_Q8" "$QWEN_Q8" "$GEMMA_F16"
```

I selected 128 evenly spaced rows in each gate, up and down projection
of the first, middle and last block of each model. I compared the default
and fitted rows against the same source, decoded the packed bytes and
checked the native W4 layout. Q8_0 inputs use the block's FP16 scale
and signed byte codes. Their reference is already quantized.

## Results on the ROCK 5B+

| Input | Relative weight error, default | Fitted | Relative reduction |
|---|---:|---:|---:|
| SmolLM2 135M Q8_0 | 16.93% | 12.77% | 24.57% |
| Qwen3.5 4B Q8_0 | 21.53% | 13.74% | 36.16% |
| Gemma 3 4B IT F16 | 19.11% | 12.99% | 32.03% |

I pooled squared errors over the sample and divided by total squared
source weight before taking the square root. All 3,456 sampled rows
improved. The search includes the baseline, so a non-increasing error
is expected by construction. The size of the reduction is the useful
result. This is an in-sample weight metric. It does not measure logits,
perplexity, generation speed or NPU execution.

Use `python3 scale_report.py` to recalculate the table from the
[measured rows](scale_probe.json). Pass a fresh probe JSON as the
argument to verify the source hashes, sample set, numeric errors and
native layout fingerprints against this run. This follows Hu's
practice of binding checks to a particular input and reference.
The model files and their weights are not part of this repository.

The next acceptance test is a same-weight, same-history quality check
against direct W4 before enabling this option in a serving profile.
Do not compare this Q8_0 conversion directly with calibrated BF16-to-C7.
