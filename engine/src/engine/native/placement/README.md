# H0 · Which branch finishes last?

I replayed the recorded host intervals before choosing a new kernel.
The scripts below need only Python 3 and the timing fixtures. They
exclude prompts, weights, output tokens and device identifiers.

## Three experts during prefill

In [the original test](../inkling/TRIAD.md), each branch ran a different
expert with a different number of rows. These times describe the schedule.
They cannot rank devices on identical work.

| Schedule | Total ms | First branch ms | Mali branch ms | GGML branch ms | Vulkan wait ms | Join saving if wait vanished, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed ARM, Mali, GGML serial | 59.70 | 5.50 | 38.22 | 15.97 | 8.30 | — |
| Same, concurrent | 48.89 | 17.74 | 48.48 | 27.48 | 9.62 | 9.20 |
| Rocket, Mali, GGML serial | 116.61 | 53.61 | 48.40 | 15.99 | 22.03 | — |
| Same, concurrent | 94.73 | 94.48 | 57.75 | 21.98 | 21.66 | 0.00 |

For each concurrent round I held branch starts fixed and subtracted the
Vulkan wait only from the end of the Mali branch. I then compared the
last finish before and after that change. Each column gives its own median
over four rounds. Host waits include device execution. Eliminating a
copy alone cannot be assumed to save that time. The three-device run
still needs work on the Rocket branch before a shorter Mali wait can help.

## Resident decode and request time

[Inkling](../inkling/JOINT.md) spent 187.47 ms of 325.28 ms per step
in MoE on A76. Attention took 105.58 ms and the head 18.89 ms.
The remaining 13.35 ms includes work outside those three timers. I
cannot attribute it to a device. Gate/up and down need separate clocks.

For [lxask](../lxask/PAIRED.md), subtracting exposed decode wait from
each request leaves 1,708.20 ms for D and 1,723.07 ms for F. These
are 84.84 and 99.71 ms above the target of 95% of CPU time.
I used unrounded samples, so the last decimal can differ from the
[initial estimate](../../../../../docs/decisions/shared-memory.md).
The fixtures preserve the C, D and F timings and raw profile fields.
The Inkling rows contain mode, steps/s, total, embedding, attention,
MoE and head time. All times are milliseconds.

Run from this directory with assertions enabled.

```sh
python3 reconstruct.py stages.json
python3 branches.py ../inkling/triad_results.json
```
