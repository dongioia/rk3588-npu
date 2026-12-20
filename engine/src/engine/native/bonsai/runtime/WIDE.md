# Joint decode on Ternary Bonsai 2.5 27B

I built a separate [resident engine](README.md) for the
[pinned 27B Q2_0 checkpoint](../../../../../../conversion/bonsai.md).
I keep the 9B executable and model check separate. I use B
prefill for 64 input tokens. Other lengths use CPU prefill.
Decode stays on the CPU unless I select a Mali path.

I used one ROCK 5B+ (S104-P), cores 4–7 at 2.4 GHz and Mali-G610
at 1 GHz with Rocket unloaded. I primed the resident graph with
one step. I ran one pair per text at 64+16, paired first on Porto
and joint first on Queue. Across the four measured requests all
68 choices and FP32 digests covering 16,885,760 logits matched
stock GGML. These are forward times. I excluded model loading,
selection and verification.

| Path | Prefill s | Decode s | Forward s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired, 288 | 22.1801 | 11.2418 | 33.4218 | 78.7207 | 39.6861 | 118.4068 |
| Joint, 240 | 22.1813 | 10.7151 | 32.8964 | 78.6859 | 39.2120 | 117.8978 |

| Path | Prefill s | Decode s | Forward s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Porto paired | 22.1678 | 11.2800 | 33.4478 | 78.7457 | 39.7012 | 118.4469 |
| Porto joint | 22.1915 | 10.7146 | 32.9061 | 78.6900 | 39.1935 | 117.8836 |
| Queue paired | 22.1924 | 11.2035 | 33.3959 | 78.6957 | 39.6711 | 118.3668 |
| Queue joint | 22.1712 | 10.7155 | 32.8867 | 78.6817 | 39.2304 | 117.9121 |

## Layout

The 64 FFN pairs each use a 5,120-element input. I put 8,704
columns per matrix on Mali. I keep the down projections separate
because they read the GLU result. I use 48 paired QKV and gate
projections with 5,120 and 3,072 GPU columns, plus 16 separate
Q projections with 6,144 GPU columns. SSM output needs its own
6,144-element input. The A76s compute the other half of each
matrix. Each pending gate needs 24 KiB of scratch space.

This gives 352 logical projections per token. Pairing gate and up
leaves 288 submissions. Pairing QKV and the attention gate saves
48 more, leaving 240. I use separate queues for Q and QKV even
though the 9B model shares one. I keep the original Q2_0 weight
codes, four FP32 accumulation lanes and two Q8_0 input scales
per block.

## Memory and checks

I first kept both the original mapped GGUF and 7,199,539,200
bytes of CPU panels. That build passed the numerical pilot.
The board guard then stopped two recovery attempts when system
swap-out counters rose. I discarded both attempts. The second
had a 13 GiB soft limit in addition to the 16 GiB hard limit.
I cannot attribute the system-wide writes to a specific process.

I removed the second CPU bank. The four A76s now transpose
the original codes in registers with [tb_rows](../ternary.inc).
I kept the resident Mali prefixes and the same guard including
the soft limit. I [repeated the numerical checks](wide_check.txt)
against ARM on one step and against stock GGML on 16 steps.
I [rejected the first QKV pair](wide_recovery.txt) after the
fence. Both the recovered request and the following CPU request
matched the reference at the end of prefill and after one step.

## Reproduction

Use a disposable copy of the source tree with the [9B build
dependencies](README.md#build-and-run). In native/bonsai, run
these commands before the build.

    mv runtime base
    python3 -IB base/wide.py runtime

Build with TARGET=bonsai as usual and keep the binaries in a
separate directory. Run [check_wide.py](check_wide.py) with the
binary, 27B GGUF, [stock reference](../PANELS.md) and action
wide-check, wide-recovery or wide-pairs. Follow the [test plugin
instructions](SINGLE.md#reproduction) for recovery only. I used
one fresh process per action. Run `python3 analyze_wide.py`
on the [records](wide_pairs.txt).
