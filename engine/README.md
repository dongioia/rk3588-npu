# Engine

The inference engine I run on the RK3588 NPU through the mainline
`rocket` driver. It does prefill and decode for one model, a 4B Qwen
quantized to W4A8.

This is a snapshot of the source as I last built and measured it, not a
tidy project. The server runs [everyday requests in Italian and
English](../results/service-latency.md), and I check every change on one
fixed request (512 prompt tokens in, 129 out, greedy). Treat it as
experimental.

I also built a separate [Inkling 2 Mini CPU graph](src/engine/native/inkling/README.md)
behind the optional `inkling-cpu` feature. Its numerical checks use
Unsloth UD-IQ3_XXS. The Rocket service above remains unchanged.

I also tested a [resident lxask adapter](src/engine/native/lxask/README.md)
with a split Q6_K output projection. I kept the four A76 cores as the
default after measuring the hybrid path.

I added the [resident Bonsai 9B command and Rust API](src/engine/native/bonsai/runtime/README.md).
Build with `TARGET=bonsai` to install the local worker and its
private GGML backend. The selector uses Mali for qualified prefill
shapes and keeps an A76 fallback.

## Where it comes from

The engine is a derivative of two projects by happyme531:

- `open_rknpu2_lm_infer` at `e1331947c00d`, the engine, in `src/engine/`
- `rknpu2_matmul_open` at `20b682d5666c`, the NPU kernels, in `src/kernels/`

Upstream targets the vendor `rknpu` driver. What I added is a `rocket`
backend (transport, bridge and stages, mostly under
`src/kernels/rocket_t1/` and `src/kernels/src/`), a W4 plan, the MTP
path, prompt lookup, buffer handling, attention and GDN on the CPU, a
causal convolution and a 4x4 W8 gate. `extra/` holds the parts of my
work that sit outside the two source trees: the driver glue in
`extra/rocket/`, the uAPI header, and a few files the build links in.

Upstream's scripts and notices are left as they are. I left out
upstream's documentation written in Chinese, so some links in the two
upstream READMEs under `src/` point to files that are not here. They
are in the upstream repositories.

## Building

On an aarch64 Linux host with cc, clang++, libclang (for bindgen), cmake,
ninja, Rust 1.95.0 with cargo, and binutils:

```
git submodule update --init
engine/build.sh
```

The script builds `librocketnpu` from the `rocket-userspace` submodule
(gregordinary, MIT, pinned to the commit I use) against the uAPI header
in `extra/uapi/`, then the C and C++ pieces in `extra/`, then the Rust
engine. The result is `mtp_bench`, a cargo example
(`src/engine/tests/tools/mtp_bench.rs`) and the binary I measure.

I checked that this builds from a clean checkout in an Arch Linux ARM
container without network access, with the crates already downloaded.
I also rebuilt it from a clean checkout of this repository's public
commit in an aarch64 Linux container; the source commit, the pinned
rocket-userspace commit and the sha256 of the binary are recorded in
`results/engine-build.txt`. I have not run that `mtp_bench` binary on
the board.

With `TARGET=server engine/build.sh` the same script builds
`open_rknpu2_lm_infer`, the binary with the `serve` command, instead of
`mtp_bench`; `TARGET` still defaults to `mtp_bench`. With the default
`OUT` the binary lands in
`engine/build/target/release/open_rknpu2_lm_infer`. This is the binary
of the NPU service. I built the current sources in an aarch64 Linux
container and [ran them on the board](../results/service-latency.md#check-of-the-public-guide).
`results/service-engine-build.txt` records an earlier build that I only
checked in the container.

To run it you need a kernel with all 18 patches in `kernel/patches/`:
the engine uses the extended submit uAPI (patches 10 and 11) and the
two private ioctls (17 and 18).

## License

AGPL-3.0. Upstream is `AGPL-3.0-only`; the files I added say
`AGPL-3.0-or-later`. The full text is in `LICENSE`.

Third-party code keeps its own terms: see
`src/kernels/THIRD_PARTY_NOTICES.md`, `src/kernels/LICENSES/` and
`src/engine/THIRD_PARTY_NOTICES.md`. Note that upstream's notice says
the license of the parts adapted from `allbilly/rk3588` is unresolved.
I have not resolved it either. The two uAPI headers in `extra/` are MIT.
