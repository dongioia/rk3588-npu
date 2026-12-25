# Answer quality in Italian and English

24–25 December 2026 · [verdicts per question](quality-it-en.json) · [questions, graders and commands](../evaluation/README.md)

The questions were written for this project: shell commands, text work, tool calls and short reasoning, each in Italian and in English. Greedy decoding, thinking disabled, one answer per question. Shell answers are executed in a container without network and checked by their effect.

## Which model for which task

Exam 1, 48 graded questions on the same board. The CPU models are Q4_K_M files on llama.cpp and four A76 cores.

| | Gemma 4 E4B, CPU | Qwen3.5 4B, CPU | Qwen3.5 4B, NPU, happyme531's weights | Granite 4.2 3B, CPU |
| --- | ---: | ---: | ---: | ---: |
| **Correct (48)** | **41** | **39** | **29** | **25** |
| Italian (24) | 19 | 19 | 16 | 13 |
| English (24) | 22 | 20 | 13 | 12 |
| Shell (16) | 13 | 13 | 6 | 9 |
| Everything else (32) | 28 | 26 | 23 | 16 |
| Mean time over all 56 prompts, s | 21.0 | 22.6 | 12.4 | 22.5 |

These are automatic verdicts. lxask Round 4, a small model for shell commands, solved all 16 shell questions on the CPU, and 3 of 5 further ones that I tried by hand. In one of those it left out the backup I had asked for, so read a command before you run it.

A difference of one to three questions means nothing here.

## Why the NPU loses answers

The Q4_K_M file on the CPU was partly lucky: in emulation the Q8_0 model, close to full precision, answers 37 of 48. The NPU still loses answers against that.

The prompt text is the same. The loss comes from the 4-bit weights: the CPU with the NPU's weights loses answers too, and a PyTorch emulation of the NPU arithmetic gives the same verdict as the board in 162 of 178 cases. happyme531's weights were calibrated on Chinese, English and mathematics. I [calibrated them again](w4a8-recalibration.md) with Italian, English and shell text.

## Recalibrated weights on the NPU

Both weight sets ran on the board with the same service. The 89 questions are exam 1 plus 41 short questions from exam 2, which were not used for calibration. I read all answers a second time without knowing which weights wrote them and corrected 7 of 178 automatic verdicts. This is why exam 1 shows 28 here and 29 above.

| | happyme531's weights | [Recalibrated weights](https://huggingface.co/dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN) |
| --- | ---: | ---: |
| **Correct (89)** | **53** | **61** |
| Italian (43) | 28 | 29 |
| English (46) | 25 | 32 |
| Shell (31) | 11 | 16 |
| Tool calls (22) | 20 | 20 |
| Everything else than shell (58) | 42 | 45 |

13 questions improved and 5 got worse. A split like this happens by chance about one time in ten, so the gain is likely and not proven. Almost all of it is in English.
