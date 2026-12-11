# Engine

The inference engine I run on the RK3588 NPU through the mainline
`rocket` driver. It does prefill and decode for one model, a 4B Qwen
quantized to W4A8.

This is a snapshot of the source as I last built and measured it, not a
tidy project. It works for one workload I qualified (512 prompt tokens
in, 129 out, greedy). Treat it as experimental.

## Where it comes from

The engine is a derivative of two projects by happyme531:

- `open_rknpu2_lm_infer` at `e1331947c00d`, the engine, in `src/engine/`
- `rknpu2_matmul_open` at `20b682d5666c`, the NPU kernels, in `src/kernels/`

Upstream targets the vendor `rknpu` driver. What I added is a `rocket`
backend (transport, bridge and stages, mostly under
`src/kernels/rocket_t1/` and `src/kernels/src/`), a W4 plan, the MTP
path, prompt lookup, buffer handling, attention and GDN on the CPU, a
causal convolution and a 4x4 W8 gate. The files in `extra/` are extra
inputs to the build that live outside the two source trees.

Upstream's own documents, scripts and notices are left as they are,
including the ones that describe how upstream works.

## Building

It does not build out of the box yet. What I know is in the way:

- Some sources include headers by absolute path, because I build in a
  container with fixed mount points: `extra/` is mounted at `/out` and
  `extra/cpu-exact/` at `/cpu-exact`. Until I fix the includes you need
  the same layout.
- It links against `librocketnpu`, from gregordinary's
  `rocket-userspace` (MIT), with INT4 packing changes. That source is
  not in this repository yet.
- It needs the uAPI from kernel patches 10 and 11 in `kernel/patches/`.
  `extra/rocket_pin_core.h` and `extra/rocket_wait_bo.h` describe two
  more driver ioctls, core pinning and a private status wait. Their
  kernel side is not in the patch series yet.
- `extra/gqa-ledger.c` is mounted as `/src-ledger.c` in my build.

The binary I measure is `mtp_bench`, a cargo example
(`src/engine/tests/tools/mtp_bench.rs`), built with clang++ for the C++
parts and `cargo rustc --release --example mtp_bench`.

## License

AGPL-3.0. Upstream is `AGPL-3.0-only`; the files I added say
`AGPL-3.0-or-later`. The full text is in `LICENSE`.

Third-party code keeps its own terms: see
`src/kernels/THIRD_PARTY_NOTICES.md`, `src/kernels/LICENSES/` and
`src/engine/THIRD_PARTY_NOTICES.md`. Note that upstream's notice says
the license of the parts adapted from `allbilly/rk3588` is unresolved.
I have not resolved it either. The two uAPI headers in `extra/` are MIT.
