# Build and run GGUF models on a ROCK 5B+

This guide covers the models that run on the CPU and Mali. For the NPU
service follow [the steps in the README](../../README.md#reproduce-the-results).

I use a 64-bit Linux host with Git, Bash, Python 3, GCC/G++, Clang, CMake, Ninja,
binutils and Rust with Cargo (edition 2024). For Mali I also install OpenSSL
development files, Vulkan headers and loader, glslang and SPIR-V Tools. I use
a Vulkan ICD that exposes the Mali device. I run the
shell blocks in the same shell from a fresh checkout.

```sh
git clone --recurse-submodules https://github.com/dongioia/rk3588-npu.git
cd rk3588-npu
repo=$PWD
work=$(mktemp -d)
mkdir -p "$work/models"
```

## Kernel

CPU and Mali inference works with your usual kernel. The NPU needs a [patched one](kernel-build.md).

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
and the links in the [model tables](../measurements.md).
Check the publisher's terms and available storage first. This example fetches
one base GGUF.

```sh
hf download prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-Q2_0.gguf \
  --revision 82265ccc78ddaac4700286a35e9badcc32376dd9 --local-dir "$work/models"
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

I keep generated shell commands as text and review them before use.
