# The 9B gate on Mali at three workgroup sizes

I kept the existing width of 64 and the global barrier. Switching
to an output buffer barrier saved 0.03 ms on average, with paired
differences from −0.92 to +1.27 ms. The two barriers traded places.
No Mali variant beat the packed A76 control on this isolated gate.

| ID | Path | Mean ms | Median ms | Range ms |
| --- | --- | ---: | ---: | ---: |
| A | Packed A76 | 14.684 | 14.644 | 14.633–14.962 |
| 0 | Mali 32 | 29.680 | 29.651 | 28.931–30.410 |
| 1 | Mali 64 | 28.928 | 28.783 | 28.521–29.647 |
| 2 | Mali 128 | 28.977 | 28.865 | 28.425–29.585 |
| 3 | Mali 64, output barrier | 28.898 | 28.294 | 28.121–30.387 |

I ran on the ROCK 5B+ with the S104-P v7.4-rc4 kernel. All three
clock samples showed both A76 clusters at 2.4 GHz and Mali-G610
at 1 GHz. I restricted the process to CPUs 4–7. Rocket was unloaded.
I used [Porto and Queue](PANELS.md#reproduction), M64 K4096 N2304,
the same resident gate weights and the same three coherent buffers.
I alternated order across rounds and inputs, excluded the first of
five rounds per input and kept eight observations per path.
All 147,456 FP32 values matched GGML byte for byte in all 50 calls.

I measured activation packing through dispatch, fence wait and
copying the result. I excluded weight setup, clearing output to NaN
and comparison. There was no competing device work. These are isolated
prefill projections. They do not predict the benefit of overlapping
CPU and GPU work in the [full graph](PANELS.md).

The device reported a maximum X size and workgroup invocation count
of 1,024 each and dispatch limits of 65,535 in X and Y. I validated
all three SPIR-V modules and checked the local sizes and presence of
NoContraction. I used compute shader write to host read dependencies
and waited for the fence before accessing the result.

## Reproduction

From a fresh build directory under the same board guard, set K to
the GGML tree used for the snapshots and src to this directory.
Run `taskset -c 4-7 bash "$src/groups.sh" "$root/snapshot"`
with K exported. The script generates a standalone test from the
gate and queue sources, checks the shaders and prints their hashes.
Run `python3 -B analyze_groups.py` to check the [records](groups.txt).
Each row gives input, round, ID, elapsed ms and mismatch count.
