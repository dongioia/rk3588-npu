# A shared activation for W4 and W8 pairs

I tested a single-row Vulkan kernel on the ROCK 5B+ with S104-P,
four A76s at 2.4 GHz, Mali-G610 at 1 GHz and Rocket unloaded.
I sent two matrices with the same input width and bit depth in
one dispatch. I kept their row scales separate on the CPU.
The kernel reads the original packed words in column order and
returns one signed 32-bit dot per output. Even at W8, the bound
of 2,560 × 128 × 128 fits in a signed 32-bit integer.

On Qwen3.5-4B I used the original checkpoint. I combined 32 FFN
gate and up pairs at W4. I combined QKV and Z at W4 and A and B
at W8 in each of the 24 recurrent layers. I never merge the W4
and W8 pairs into the same dispatch. On Gemma 3 4B IT I used the
[existing direct W4 conversion](../../../../../../conversion/gemma-quality.md)
on the F16 weights of all 34 FFN pairs. My reference is the same
quantized matrix. The quality limits of that conversion still apply.

I used two deterministic signed activation vectors per pair. The
[checks](checks.txt) cover the integer dots against scalar CPU
unpacking and the same FP32 row scaling of these dots. I rejected
a completed submission on each model, replaced both outputs with
CPU results and checked the following CPU call. I measured no
end-to-end timing here. This is an independent kernel check. The
existing [Rust loader](../../../src/model/projection.rs) already
concatenates compatible quantized projections for its backend.

## Reproduction

Set src to this directory and run its build.sh from a fresh
directory. Use an external board guard and the CPU sampler from
bonsai/a76.py. Set PYTHONPATH to the repository's conversion
directory, disable the Mesa shader cache and use a single BLAS
thread. In a shell pinned to cores 4–7 run the following for
each model. Use qwen with the Safetensors directory and gemma
with the original F16 GGUF.

    set -o pipefail
    python3 -B "$src/inputs.py" "$model" "$weights" | python3 -IB "$sampler" "$model.freq" ./rows_test

Keep the pipe private. It carries the packed weights.
