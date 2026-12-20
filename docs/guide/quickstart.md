# Build and run on a ROCK 5B+

I use a 64-bit Linux host with Git, Bash, Python 3, GCC/G++, Clang, CMake, Ninja,
binutils and Rust with Cargo (edition 2024). For Mali I also install OpenSSL
development files, Vulkan headers and loader, glslang and SPIR-V Tools. I use
a Vulkan ICD that exposes the Mali device. The kernel build needs the usual
[Linux build tools](https://docs.kernel.org/process/changes.html). I run the
shell blocks in the same shell from a fresh checkout.

```sh
git clone --recurse-submodules https://github.com/dongioia/rk3588-npu.git
cd rk3588-npu
repo=$PWD
work=$(mktemp -d)
mkdir -p "$work/models"
```

## Apply the NPU series only if building a kernel

CPU and Mali inference can skip this step. I start with a clean upstream
tag, a configured Git identity and an empty output directory. The series
targets this tag. I stop on the first failed patch or tree mismatch.

```sh
(
  set -eu
  git clone --depth=1 -b v7.4-rc4 https://github.com/torvalds/linux.git "$work/linux"
  cd "$work/linux"
  test "$(git rev-parse HEAD)" = b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f
  git am "$repo"/kernel/patches/00*.patch
  test "$(git rev-parse 'HEAD^{tree}')" = e4fb13924f1d768c4736117bd1b5ed33966814c1
  export ARCH=arm64 LOCALVERSION=
  out="$work/kernel"
  mkdir "$out"
  make O="$out" defconfig
  scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/kernel/config/rock-5b-plus.fragment"
  make O="$out" olddefconfig
  make O="$out" -j4 Image modules rockchip/rk3588-rock-5b-plus.dtb
)
```

This builds artifacts only. It leaves the bootloader, modules and running kernel
untouched. Check [source pins](kernel-source.md), [configuration, DTB and module
staging](kernel-build.md) and [board limits](../../kernel/STATUS.md) before
considering a separate test boot. The four [GPU clock changes](../../kernel/GPU-SCMI.md)
are separate from these 18 patches.

## Build the local engine

```sh
git submodule update --init --recursive
TARGET=mtp_bench bash engine/build.sh
TARGET=server bash engine/build.sh
bin="$repo/engine/build/target/release"
"$bin/open_rknpu2_lm_infer" serve --help
```

I use the default output directory and Cargo target directory. The benchmark
is under `$bin/examples/mtp_bench`. For [the separate Bonsai 9B worker](../../engine/src/engine/native/bonsai/runtime/README.md)
I also build the pinned llama.cpp libraries on the A76s.

```sh
export K="$work/ggml"
git clone https://github.com/ggml-org/llama.cpp.git "$K/src"
git -C "$K/src" checkout --detach 7b923e60af99239b876f33c192b736623ab573cf
taskset -c 4-7 cmake -S "$K/src" -B "$K/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
taskset -c 4-7 cmake --build "$K/build" --target llama -j4
TARGET=bonsai bash engine/build.sh
```

## Download one model at a time

I use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
and the links in the [model tables](../../README.md#models-and-performance).
Check the publisher's terms and available storage first. These examples fetch
one base GGUF or the complete native checkpoint directory.

```sh
hf download prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-Q2_0.gguf \
  --revision 82265ccc78ddaac4700286a35e9badcc32376dd9 --local-dir "$work/models"
hf download happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588 \
  --revision 1c568f0f49451e950ee31c1f04b39e9d0c2957d5 --local-dir "$work/models/qwen"
```

For another GGUF, take the repository, revision and file name from its link.
For lxask use the GitHub release asset. I verify [Bonsai digests](../../conversion/bonsai.md)
and [Inkling and lxask digests](../../components.yaml) before loading.
I have not established redistribution rights for the lxask weights.

## Run a task

I pass JSON lines to a single 9B process. The first request completes a
sentence. The second uses the same weights with a fresh context.

```sh
model="$work/models/Ternary-Bonsai-2-9B-Q2_0.gguf"
printf '%s\n' '{"prompt":"The capital of Italy is","max_tokens":8}' \
  '{"prompt":"Three uses of a wind turbine are","max_tokens":24}' |
  taskset -c 4-7 "$bin/bonsai" "$model" auto
```

I use `cpu` in place of `auto` to force CPU placement. Auto checks prompt
length and GPU availability. Decode defaults to CPU. The [joint option](../../engine/src/engine/native/bonsai/runtime/RECURRENT.md)
targets the qualified 64-token workload. Keep the sibling bonsai-runtime
directory with the executable. Other GGUF files need their [own backend](../../engine/src/engine/native/placement/graph/REQUESTS.md).

For Qwen I use the [loopback service](../../service/README.md) with the
native checkpoint. My guarded Rocket profile uses three NPU cores, a
4,096-token context, chunks of 128, one microbatch, CPU mask 0xf0 and a
pre-existing tuning cache. The supervisor supplies the lock and deadline.
CPU fallback requires both a separate llama-server and its Q8_0 GGUF.
With the service already running locally without authentication, I request
a deterministic completion from another shell.

```sh
curl -fsS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","prompt":"Water freezes at","temperature":0,"max_tokens":12,"rocket_batch_tail":"auto"}'
```

I keep generated shell commands as text and review them before use.
