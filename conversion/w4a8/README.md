# Recalibrating the 4-bit weights

These scripts build my recalibrated 4-bit weights for Qwen3.5 4B from the published checkpoint of
happyme531 and the original model. The results are in
[w4a8-recalibration.md](../../results/w4a8-recalibration.md).

You do not need them to use the weights: those are
[on Hugging Face](https://huggingface.co/dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN).

## What the method does

The checkpoint stores 197 matrices at 4 bits and 52 at 8 bits, one scale per output row. I replace only
the codes and scales of the 4-bit matrices.

1. I write the original weights in the basis the NPU uses: the normalization gains folded into the
   matrices, and the residual stream rotated by the same signed Hadamard matrix.
2. The original model answers 1053 Italian and English prompts. Its tokens are the calibration data.
3. Stage 1 is GPTQ on those tokens.
4. Stage 2 keeps the codes and trains one multiplier per row. The target is the next-token distribution of
   the original, with 8-bit activations in the loop. 76 answers and four sets of held-out tasks stay out of
   training. The held-out tasks choose the epoch.

`emulator.py` reproduces the arithmetic of the NPU in PyTorch FP32. All training and checks run there.

## Why the tile geometry must not change

The NPU accumulates a matrix product in 16 bits, one slice of the input (a K tile) at a time. The largest
safe K tile depends on the sums of the codes in each row. The engine has these sizes compiled in, per
matrix, and it reuses execution plans that were measured for them. So each new matrix must have exactly
the same largest safe K tile as the matrix it replaces. A smaller one would not run on the compiled
engine, and a larger one would be another geometry without a measured plan.

Stage 1 enforces this. Rows that would overflow get a larger scale. If no row fills the tile, one row is
filled up to the limit. Stage 2 only changes scales, which do not enter the sums.

## Requirements

A GPU with 32 GB and CUDA. I used a Tesla V100 32GB. Versions are in [requirements.txt](requirements.txt):
Python 3.12.3, PyTorch 2.14.0 with CUDA 12.6, Transformers 5.24.1, safetensors 0.8.0, NumPy 2.5.4, and
gguf 0.19.0 for the first step. `plans.py` also needs a C compiler. The scripts need no network.

Host memory matters too. The peak resident memory I measured was 33.5 GiB for `rotate.py` and 32.1 GiB for
`calibrate.py` and for `tune.py`. My host has 58 GiB of usable RAM. I did not test a smaller one.

## Inputs

| Input | Source | Revision |
| --- | --- | --- |
| Base checkpoint | [happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588](https://huggingface.co/happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588) | `1c568f0f49451e950ee31c1f04b39e9d0c2957d5` |
| Original model | [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), file `Qwen3.5-4B-Q8_0.gguf` | `e87f176479d0855a907a41277aca2f8ee7a09523` |
| Plans of the base checkpoint | [service/plans/published](../../service/plans/published) | this repository |

The original model is the Q8_0 GGUF, 4,482,403,488 bytes. I did not use the FP16 weights.

SHA-256 of the GGUF and of the four base shards that change:

```text
10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1  Qwen3.5-4B-Q8_0.gguf
dad8c908b0d7e30542672bccc75bb17d02170773d86e0a40df9ab6d7e3a98322  model-00001.safetensors
e7a7c72f6d6c77a44aa0a621cdc32a8b3b5c22c08b1fc21f21aa6a9eb2165ea3  model-00002.safetensors
40dd9f0d91886f8e9f0ebc32064eaa249a38ead468755afd5f180864ad6a074e  model-00003.safetensors
241b4e7ecbec09a3c26d251f8721147c32e4be0b05566b31a06c3cfaf37342ca  model-00004.safetensors
```

## Commands

Run them from this directory, in this order. `BASE` is the base checkpoint, `GGUF` the original model,
`WORK` an empty directory on a disk with at least 20 GB free, `OUT` the new checkpoint.

```sh
python3 rotate.py      --base "$BASE" --original "$GGUF" --work "$WORK"   # WORK/orig-rot.safetensors
python3 generate.py    --base "$BASE" --work "$WORK"                      # answers of the original model
python3 calibrate.py   --base "$BASE" --work "$WORK"                      # stage 1, WORK/v4.safetensors
python3 tune.py        --base "$BASE" --work "$WORK"                      # stage 2, WORK/v4t.safetensors
python3 export.py      --base "$BASE" --weights "$WORK/v4t.safetensors" --out "$OUT"
python3 geometry.py    "$BASE" "$OUT"                                     # must report no other K tile
python3 plans.py       --base "$BASE" --model "$OUT" \
    --base-cache ../../service/plans/published --new-cache "$WORK/plans"
```

`export.py` rewrites four shards and hard links every other file of the base checkpoint into `OUT`, which
must be new or empty. The linked files are shared with `BASE`, so replace them instead of editing them in
place.

## What to expect

Times are for the V100 32GB.

| Step | Time | Lines to check |
| --- | --- | --- |
| `rotate.py` | under 1 minute | `distance from +-1/sqrt(n) 3.63e-02, orthogonality 2.34e-14`, 249 tensors |
| `generate.py` | about 17 minutes | 1053 calibration answers, 218,799 tokens |
| `calibrate.py` | about 14 minutes | see below |
| `tune.py` | about 35 minutes, 25.8 GB of GPU memory | see below |
| `export.py`, `geometry.py`, `plans.py` | about 1 minute, no GPU | see below |

Stage 1:

```text
train 977 203057 tokens; dev 76
K tiles of the base weights [1568, 1696, 1728, 1760, 1792, 1824, 1856, 1888, 1920, 1952, 2048]
matrices without a filled row 0 groups that would change tile 0 []
rows rescaled: mean share 0.142
```

Some `row trimmed` lines are normal. Stage 2, lower is better:

```text
teacher states 168625 answer tokens
KL base held 0.0964 dev 0.0902
KL v4 held 0.0518 dev 0.0430
epoch 1 train 0.0385 held 0.0511 dev 0.0419
epoch 2 train 0.0310 held 0.0495 dev 0.0397
epoch 3 train 0.0271 held 0.0493 dev 0.0386 multipliers 0.959..1.039
```

The last three steps:

```text
verified: 197 new 4-bit matrices, 52 unchanged 8-bit; changed shards [...] 2.46 GB
groups 125 125 with another K tile: 0 []
K tiles 373 groups with a plan 38 4-bit plan files 190
```

The stage 1 and 2 lines come from the run that produced the published weights. That run used my working
scripts, of which these are a cleaned copy.

## What a second run reproduces

I ran the cleaned scripts again from the start on the same V100. The published `v4t` is the stage 2 output
of the first run. The file itself is not online; its codes and scales are in the published shards.

| Output | Against the published run |
| --- | --- |
| `orig-rot.safetensors` | identical, byte for byte |
| `generate.py`, 1053 calibration and 72 held-out answers | identical tokens |
| Stage 1 | the log lines above; all codes of the 197 matrices equal those of the published `v4t` |
| Stage 2 codes and K tiles | identical |
| Stage 2 scales | not identical: 0.34% apart on average, 2.9% at most |
| `export.py`, `geometry.py`, `plans.py` on the published `v4t` | identical shards and plans |

The stage 2 lines of the second run:

```text
KL base held 0.0964 dev 0.0902
KL v4 held 0.0518 dev 0.0430
epoch 1 train 0.0390 held 0.0515 dev 0.0414
epoch 2 train 0.0336 held 0.0506 dev 0.0396
epoch 3 train 0.0267 held 0.0483 dev 0.0387 multipliers 0.959..1.039
```

Stage 2 trains on the GPU and does not give the same bits twice. I checked that my working script has the same
behaviour: on a small subset, two runs of it differ from each other as much as from the cleaned script.

The second set is about as close to the original as the published one by KL. It is not the same model to
the last token. In the emulator, its greedy answer to the fixed request leaves the board's tokens at token
80 of 129, while the published set keeps all 129. I did not run the second set on the board.

## How to check the result

SHA-256 of the weight set and of the four new shards:

```text
8e5eaec7173394741606bb55b9ae782dce75b7b5ff861293d76a69f3d83ed546  v4t.safetensors
f323597661c6e6b9fea62de4f565c77c4a515b130f65d6263d4adcfc22181304  model-00001.safetensors
6d9626f00755f48e59d0f2b79c835827a034ed16d11424abfcf79563ff9ee30c  model-00002.safetensors
b18de118f446a53b55635e8790463a005355480e60ad39a965df65c6f49dcd01  model-00003.safetensors
f921ac509afa985522adfeb75745001e34ec1485ab498d83dfb439f1d399a3e4  model-00004.safetensors
```

For the published set, the plans equal [service/plans/recalibrated](../../service/plans/recalibrated):

```sh
diff -r "$WORK/plans" ../../service/plans/recalibrated
```

These sums identify the published set. A set you train yourself will have another checksum. Check its
geometry and its stage 2 numbers, and test it on the board before you use it. The plan file names
depend on the codes and on the scales, so its plans have other names. `plans.py` handles that.

`check_request.py` runs one request in the emulator and compares the greedy tokens with those of the board.
My fixed request has 512 prompt tokens, and the 129 ids the board gave for it are in
[rocket-tail.json](../../results/rocket-tail.json). The emulator gave the same 129 tokens as the NPU, with
the base weights and with the published new ones.

```sh
python3 -c 'import json; print(json.dumps(json.load(open("../../results/rocket-tail.json"))["requests"][0]["ids"]))' > "$WORK/ids.json"
python3 check_request.py --base "$BASE" --prompt-ids ../../evaluation/prompt512.json \
    --reference-ids "$WORK/ids.json" "$WORK/v4t.safetensors"
```

## Tests

No GPU and no download. They need PyTorch, safetensors and NumPy, and take a few seconds. The plan tests
are skipped without a C compiler.

```sh
python3 -m unittest discover -s .
```

## Credits

The base checkpoint and the rotated format are by happyme531. The model is Qwen3.5 4B by the Qwen team,
quantized to Q8_0 by Unsloth. GPTQ is the method of Frantar et al.
