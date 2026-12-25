# lxask with checked guesses

`ask` answers shell questions with [lxask's](https://github.com/arxhr007/lxask) Round 4 model on the four Cortex-A76 cores. It guesses the next tokens and lets the model check them together. The answers are the same as with one token at a time, and they arrive in about a fifth less time.

125 questions from lxask's own exams, none of them in the table of examples, 2,112 output tokens, ROCK 5B+, Linux 7.4 with [the patches of this repository](../../../../../../kernel/README.md), governor `performance`, 25 December 2026:

| | One token per pass | With guesses |
| --- | ---: | ---: |
| First token, ms | 294 | 363 |
| Whole answer, ms | 1,157 | 895 |
| Tokens per second after the first | 18.4 | 29.9 |
| Same answer, token by token | | 125 of 125 |

The first token comes later because the first guesses are checked in the same pass as the question. Eight questions of up to 3,000 characters also gave the same answers.

I compared it with the [resident CPU program](../README.md) I used before in another session, on a different 7.4 kernel. The average answer took 0.89 s instead of 1.33 s. 22 of the 125 answers differ between the two. The model, the prompt and the choice of tokens are the same, but the two programs round differently, and where two tokens score almost the same that decides. To see whether one of them is worse I expanded the same weights to 32-bit floats and answered the questions without rounding them to 8 bits: the old program agrees with that reference on 107 answers and the new one on 105. I treat them as equal.

## Why it is faster

Memory bandwidth limits this model. One pass reads the whole model whether it scores one row or eight, so the extra rows cost only arithmetic. On this board a pass takes 54 ms for one row, 85 ms for four and 156 ms for eight.

1. **Guesses.** Shell commands repeat. A table built from 32,345 example commands, plus the words of the question and the answers to the twelve most similar examples, proposes the next three or seven tokens. The model scores them all in one pass and keeps them up to the first wrong one. It proposes nothing when the odds do not pay for the extra rows. The model still chooses every token.
2. **Four-row kernels for the A76.** With llama.cpp's own four-row kernels the four-row pass took 113 ms. GCC spills most registers of the intrinsic loops, so I wrote the loops for Q4_K and Q6_K in assembly. Q4_K went from 20.3 to 27.5 billion multiplications per second and core.
3. **Same bits for any number of rows.** llama.cpp's four-row Q6_K kernel multiplies and adds in two steps where the one-row kernel uses one fused step. The scores differ in the last bits, and 16 of the 125 answers changed with guesses on. My kernels return the bits of the one-row kernels, and the build ends with a test of that. Attention has the same problem in two places. The default path rounds differently from eight rows up, so I turn on flash attention and keep passes below 64 rows. Flash attention itself splits the sum of a single row between threads once the cache holds 512 cells, so the patch turns that off.

## Build and run

Run the first four commands in this folder, on the board or on any arm64 Linux machine with GCC, CMake and Python 3. Use GCC: the test of the kernels fails with a compiler that joins multiplications and additions differently. I tested GCC 16.1 and llama.cpp 5f436dd.

```sh
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 5f436dddb440a288ee5611d7d1eca564a6aca9f4
git clone https://github.com/arxhr007/lxask && git -C lxask checkout 70667dad989e293a425466f209a66b8fc6e8e5f8
sh build.sh llama.cpp ./ask
python3 examples.py lxask data
```

The model is `lxask-round4-Q4_K_M.gguf` from [lxask's releases](https://github.com/arxhr007/lxask/releases/tag/v1.5.18). Write one question per line:

```sh
echo "show the ten largest files here" | taskset -c 4-7 ./ask lxask-round4-Q4_K_M.gguf data/prompt data/examples.txt
```

The program needs about two seconds to build the table. It does that on the small cores and answers without guesses until the table is ready. **Read each command before you run it.**

To repeat the comparison with the same 125 questions, about four minutes:

```sh
taskset -c 4-7 ./ask lxask-round4-Q4_K_M.gguf data/prompt data/examples.txt --check data/questions.txt
```

## Files and licenses

| File | Content |
| --- | --- |
| `ask.cpp` | The program |
| `a76-gemm.inc` | The two kernels, for llama.cpp's `repack.cpp` |
| `patch-llama.py`, `build.sh` | Patch and build llama.cpp and the program |
| `test-kernels.cpp` | Compare the four-row kernels with the one-row kernels bit by bit |
| `examples.py` | Extract the examples, the system prompt and the exam questions from a checkout of lxask |

These files use the MIT license, like llama.cpp and lxask. I do not copy lxask's examples here.
