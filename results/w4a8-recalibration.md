# Recalibrated 4-bit weights for Qwen3.5 4B

25 December 2026 · [method and commands](../conversion/w4a8/README.md) · [answers on the board](quality-it-en.md)

The new set replaces the codes and scales of the 197 matrices that the NPU runs at 4 bits. The 52 matrices at 8 bits, the format, the file sizes and the tile geometry stay the same, so the engine needs no change and runs at the same speed.

The reference is Qwen3.5 4B at Q8_0, the version I had closest to full precision.

| Distance from the Q8_0 model | Published | Recalibrated |
| --- | ---: | ---: |
| KL divergence on tasks kept out of calibration | 0.0964 | 0.0493 |

| Speed on the board | Published | Recalibrated |
| --- | ---: | ---: |
| Fixed 512 + 129 request, s | 19.88 | 19.90 |
| Milliseconds per token | 124.3 | 124.5 |

Both sets produce the same 129 token IDs on the fixed request.

## Correct answers in simulation

The emulator follows the NPU arithmetic in PyTorch. I drew four answers for each of 168 questions, with automatic verdicts.

| | Q8_0 | Published | Recalibrated |
| --- | ---: | ---: | ---: |
| All | 63.1% | 58.5% | 60.6% |
| Italian | 57.7% | 55.7% | 54.5% |
| English | 68.5% | 61.3% | 66.7% |

The difference between the two 4-bit sets is 2.1 points, with a 95% interval from −2.2 to +6.4. With a single greedy answer on the 120 questions of exam 2, read a second time, the counts were 78, 75 and 74. On the board the new weights answered 61 of 89 questions against 53.

What I conclude: the new weights follow the Q8_0 model more closely, and that is measured. The gain in correct answers is probable, is in English and shell, and needs more questions to be proven. In Italian I see no gain. There the model itself is the limit.
