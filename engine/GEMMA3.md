# Gemma 3 4B text experiment

I added an opt-in entry for `gemma3_text` to the dense engine. The
default family list stays unchanged. I keep model semantics in the
dense graph and reuse the projection loader. The accelerator interface
receives no new model-specific operations.

The accepted configuration uses tied embeddings, effective RMS gains
from [the GGUF export](../conversion/README.md), Q/K normalization,
post-branch normalization before residual addition and tanh GeGLU.
Every sixth layer uses global RoPE with linear scaling by eight.
The others use local RoPE. The loader caps context at 1,024 so causal
attention always fits the local window. I reject multimodal configs,
unsupported softcaps and unexpected dimensions.

## Check on AArch64

Initialize the pinned submodule and use the normal engine dependencies.
From the repository root, with the locked crates cached and
GEMMA_CHECKPOINT pointing to the absolute path of a direct export, run

```sh
set -eu
export GEMMA_CHECKPOINT
export CARGO_BUILD_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2 CARGO_NET_OFFLINE=true
export OUT="$PWD/tmpbuild" TARGET=server CARGO_FLAGS="--locked --features model-gemma3"
export CARGO_TARGET_DIR="$OUT/target"
bash engine/build.sh
cat >"$OUT/test-link.sh" <<'EOF'
#!/bin/bash
case " $* " in
 *" --test "*) exec "$@" -C opt-level=1 -C lto=off -C codegen-units=8 -C link-arg="$OUT/gate.o" -C link-arg="$OUT/head.o" -C link-arg=-Wl,--wrap=g1w8_rocket_submit_tasks_pre -C link-arg="$OUT/w8-ledger.o" -C link-arg="$OUT/libw8-provider.a";;
 *) exec "$@";;
esac
EOF
chmod 700 "$OUT/test-link.sh"
export RUSTC_WORKSPACE_WRAPPER="$OUT/test-link.sh"
export RK_NPU_MATMUL_ROOT="$PWD/engine/src/kernels/rocket_t1"
export RK_NPU_ENABLE_TRACE=OFF RKNPU_PROJECT_NAME=open_rknpu2_lm_infer
cd engine/src/engine
cargo test --release --offline --locked --no-default-features --features model-gemma3 --lib gemma3 -- --nocapture
cargo test --release --offline --locked --no-default-features --features model-gemma3 --lib gemma3_cpu_loads_real_checkpoint -- --ignored --nocapture
```

I built the server with default families plus Gemma. I compiled the test
binary with Gemma alone and reduced optimization for the test harness.
The full default test suite requires two Qwen fixtures absent from this
checkout, `official_config.json` and `official_tensor_names.json`.
I did not substitute generated data for them.

The real checkpoint test opens the tensor store and checks the embedding,
gains and projection data across 34 layers. It does not evaluate logits.
The [CPU quality measurements](../conversion/gemma-quality.md) use llama.cpp.

## Service boundary

The current Rocket session requires 4,096 positions and the G1 setup.
I left that guard intact. This export contains no tokenizer or chat
template. Before enabling the service I need a separate short-context
session profile, tokenizer and stop-token checks, and comparison of
intermediate activations and logits against the same weights on CPU.
Only then can I measure real W4A8 execution and decide where to use W8.

On the ROCK 5B+ I passed four Gemma graph and configuration tests, two
registry tests and two checkpoint tests. I then explicitly ran the
real-checkpoint test. It read all 238 W4 projections in 44.49 seconds
with Rocket unloaded. This timing covers the loader check alone.
