# Engine build

**For the NPU service** run this at the root of the clone. The server is
`engine/build/target/release/open_rknpu2_lm_infer`. I built it this way and
[ran it on the board](../../results/service-latency.md#check-of-the-public-guide).

    git submodule update --init
    TARGET=server bash engine/build.sh

The [prerequisites](#prerequisites) are the same for both binaries. The rest
of this page is about the benchmark binary.

This guide rebuilds `mtp_bench` from a clean clone of this repository on
an aarch64 Linux host. `mtp_bench` is the benchmark binary of the engine
in `engine/` (a cargo example,
`src/engine/tests/tools/mtp_bench.rs` under `engine/`); what it measures
and the license are described in `engine/README.md`, not here. The guide
stops at the built binary. I have not run this one on the RK3588.

## What is recorded

The record is [results/engine-build.txt](../../results/engine-build.txt).
It holds:

- `source`: the repository commit the engine source came from,
  `c81cc3fae20a0800482373a0d09306a9f62a12b5`.
- `rocket_userspace`: the pinned submodule commit,
  `12254e48d965abe50b643109f14f9e0f318eeac6`, checked out with
  `git submodule update --init`.
- `sha256`: the digest of the binary the rebuild produced, and `machine`
  from `readelf -h`: `AArch64 (ELF64)`.
- the toolchain the rebuild ran with: gcc 16.1.1, clang 22.1.6,
  rustc and cargo 1.95.0, cmake 4.3.3.

The rebuild ran in an aarch64 Linux container from clean sources (a git
archive of the commit and of the pinned submodule, no build objects from
earlier work reused), and the Rust crates were downloaded during it: no
cargo cache was reused.

## Prerequisites

- An aarch64 Linux host.
- The tools `engine/build.sh` names in its header: cc, clang++, cmake,
  ninja, cargo and binutils (the script uses `nm` and `objcopy`).
- libclang, which bindgen loads (`libclang-dev` on Debian, part of `clang` on
  Arch), and Rust 1.95.0. With rustup, `rust-toolchain.toml` selects it.
- Network access for the two fetches a clean build makes: the
  `rocket-userspace` submodule, cloned from GitHub, and the Rust crates
  cargo downloads. A build without network access needs both already in
  place: the submodule materialized and the cargo registry populated.

## Build

Start at the root of the clean clone and initialize the submodule:

    git submodule update --init

Verify the pin before building: the command must print
`12254e48d965abe50b643109f14f9e0f318eeac6`, the `rocket_userspace=`
line of the record.

    git -C engine/third_party/rocket-userspace rev-parse HEAD

Then build:

    engine/build.sh

`git submodule update --init` checks out that pinned commit in
`engine/third_party/rocket-userspace`. The script builds `librocketnpu`
from the submodule against the uAPI header in `engine/extra/uapi/`,
then the C and C++ pieces in `engine/extra/`, then the Rust engine with
cargo, `--locked` by default. `TARGET` defaults to `mtp_bench`;
`TARGET=server` builds the server binary instead, which
`engine/README.md` describes. `OUT` overrides the build directory.

The script resolves its own location, so the default build directory is
`engine/build` next to the script, wherever you start from, and the
binary lands at

    engine/build/target/release/examples/mtp_bench

The script's last line prints that path (`built: ...`): the output is
`$OUT/target/release/` plus the example name from the script's target
table.

## Check the build

Confirm the binary exists where the script printed it and that its
header reads AArch64, as the record's `machine=` line does:

    readelf -h engine/build/target/release/examples/mtp_bench

Compare the digest with the record's `sha256=` line:

    sha256sum engine/build/target/release/examples/mtp_bench

The recorded digest identifies the recorded build. Whether a rebuild
matches it byte for byte depends on the toolchain; the record lists the
versions the recorded build used. The record covers the engine at commit
`c81cc3f`. The engine has changed since then, so build that commit if you
want to compare digests.

## Reproduced build, not a measurement

The record is a build check. The binary it describes has not been run on
the board, and it is not the binary behind the numbers in
`engine/README.md`; physical measurement on the RK3588 is a separate
step. Running the binary needs a kernel with all 21 patches in
`kernel/patches/`: the engine uses the extended submit uAPI (patches 11
and 12) and the two private ioctls (17 and 18), as `engine/README.md`
states. This guide claims nothing about running or measuring.
