# rk3588-npu

This is where I keep my work on running a language model on the RK3588
NPU with a mainline kernel and the `rocket` driver, so without the
vendor kernel. I test on a Rock 5B+.

## Where it stands

Not ready for daily use. The model runs today, but only by hand.

| Part | State |
|---|---|
| Kernel | A branch of 17 commits on top of a 7.4 base. Not published yet, and there is no guide. |
| Engine | Prefill and decode both run on the NPU. It derives from happyme531's work (AGPL-3.0). The source is not in this repository yet. |
| Model | A 4B Qwen quantized to W4A8, public, Apache-2.0. |
| Service | There isn't one. For now a launcher reloads the model on every request. |
| Mesa | `rocket` with teflon for int8 convolutional networks. A separate track: the LLM does not go through it. |

The exact repositories and commits are in `components.yaml`. Where a
field says "unverified" I have not checked it yet. It does not mean the
detail is unimportant.

## Where to look

- `STATUS.md`: what is done and what comes next.
- `components.yaml`: components, commits and licenses.
- `docs/decisions/`: the basic choices, one per file.
- `results/`, `docs/guide/` and `packaging/`: empty for now. They will
  hold measurements, install guides and packages.

## Licenses

What lives in this repository is under the MIT license (`LICENSE`).

The components are not: each keeps its own, and they differ. GPL-2.0
for the kernel, AGPL-3.0 for the engine, Apache-2.0 for the model, MIT
for Mesa. Check `components.yaml` before reusing anything.
