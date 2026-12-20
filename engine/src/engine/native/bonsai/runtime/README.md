# Resident Bonsai 9B in the engine

I closed [T5.35](../T535.md) and moved the verified projections
into a serial engine session. I use the same local worker from
the Rust library and the command line. It loads one model, keeps
packed weights across requests and clears recurrent state before
each prompt. It needs no reference file or benchmark inputs.

I kept the pinned llama.cpp graph, tokenizer and GGML operators.
The engine selects the placement and adds its own packed ARM
and Vulkan kernels. I did not change the Qwen HTTP service,
install a daemon or enable Rocket for this model.

For 64-token prompts I also tested [joint decode](RECURRENT.md).
Set "decode" to "joint" or use Decode::Joint in Rust. I count
both types of pair in decode_pairs. A complete step has 32 FFN
pairs and 24 QKV pairs. I keep the gate in a private buffer until
its original graph node. The default remains CPU.

## Build and run

I used the [9B base GGUF](../../../../../../conversion/bonsai.md)
with SHA-256
`1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d`.
The worker checks the size and digest at startup. Other models
are outside this adapter. Keep the model immutable.

I built on a ROCK 5B+ with Rust 2024, Python 3, GCC, Ninja,
OpenSSL development files, Vulkan headers and loader, glslang
and SPIR-V Tools. Set K to the parent of src and build in the
[pinned GGML tree](../../inkling/README.md#cpu-validation-on-the-rock-5b).
I used revision 7b923e60af99239b876f33c192b736623ab573cf,
shared libraries, Ninja and compile_commands.json. The build
checks the GGML CPU source digest and relinks a private copy.
Run from the repository root under the board guard.

```sh
export K
TARGET=bonsai bash engine/build.sh
bin=engine/build/target/release/bonsai
printf '%s\n' '{"prompt":"Hello","max_tokens":8}' | taskset -c 4-7 "$bin" "$model"
```

Keep the executable and its sibling bonsai-runtime directory
together. The existing engine executable also accepts
`bonsai MODEL.gguf [auto|cpu]` when built beside that directory.
Set BONSAI_CPU_ONLY=1 at build time to omit the Vulkan plugin.
I tested the missing-plugin path by removing the plugin from
a private copy of the installation.

Send one JSON object per line. Supply either a raw prompt string
or an array of token IDs named tokens. The tokenizer adds no
special tokens or chat template. I use greedy selection, stop at
end of generation and return text and token IDs. max_tokens
defaults to 16. Input plus output must fit 2,048 tokens. A
request with cpu set to true bypasses Mali for that request.
The cpu command argument disables Mali for the whole session.
The optional audit flag returns SHA-256 over consecutive raw
FP32 logit vectors. I leave it off for ordinary generation.

## Paired gate and up

I added [paired decode](GROUP.md) for the 9B checkpoint.
Select it in an auto session with a request like this.

```json
{"prompt":"The capital of Italy is","max_tokens":17,"decode":"paired"}
```

In Rust call `generate_with_decode` with `Decode::Paired`.
The engine reports logical projections in decode_calls, completed
pairs in decode_pairs and successful submissions in
decode_submissions. I keep the CPU override and the original
mali mode. The automatic decode default remains CPU. I use
paired-check only in validation because it recomputes GPU columns
on ARM. Timing results cover warm requests with a 64-token prompt.

## Single-token generation

I added [Mali decode](SINGLE.md) as an explicit option. To
use it, send a request like this to the auto session.

```json
{"prompt":"The capital of Italy is","max_tokens":17,"decode":"mali"}
```

I use the A76s for decode when the field is absent, auto or cpu.
The cpu command argument and a request with cpu set to true take
priority. The Rust API exposes `generate_with_decode` with
`Decode::Mali`, `Decode::Cpu` or `Decode::Auto`. Normal
`generate` calls keep the previous default. Use decode set to
check only for verification. It recomputes GPU decode columns
on ARM and asserts equality. Set timing to true to return
forward_ns in the order prefill, decode, CPU prefill, CPU decode.

The response separates prefill path and mali_calls from
decode_path and decode_calls. A single generated token needs only
prefill and reports none for decode_path. If the driver lacks
packed integer dots the worker can finish on the CPU. I qualified
decode timings with 64 input tokens. On other lengths Mali may
have to pack most weights during the first decode step.

## Selection and recovery

| Input tokens | Auto prefill | Expected Mali calls |
| --- | --- | ---: |
| 32 or 128 | [R](../LENGTHS.md), FFN gate and up | 62 |
| 64 | [B](../SSM9.md), R plus down, QKV/Q, attention gate and SSM output | 173 |
| Other | Packed A76 | 0 |

I split half the columns of eligible matrices. The hook checks
type, dimensions, layout, worker count and operator name.
The response gives completed calls in the five groups above.
I have not qualified B at 32 or
128 tokens. Larger inputs use CPU prefill batches of at most 128.

The worker loads Vulkan separately. A missing plugin or loader
keeps it on CPU. After a device, submission or completion error
the four CPU workers recompute the entire missing prefix before
scaling. The response reports cpu-recovery. Later requests stay
on CPU until restart. A failed Vulkan call can leave a mixture
of completed GPU and CPU operations in that first request.
This covers reported failures. It does not guarantee recovery
from a hung driver, process failure or exhausted system RAM.

## Rust

I expose [bonsai::Session](../../../src/bonsai_session.rs) in
the engine crate. I pass the installed command path and model
path to Session::open. Session::generate takes an exclusive
borrow. The worker exits when I drop the session. See the
[board check](session_check.rs) for token and text requests.

## Acceptance

I used S104-P, four A76s at 2.4 GHz and Mali-G610 at 1 GHz
with Rocket unloaded. I ran [these cases](checks.txt) against
the [stock length oracle](../LENGTHS.md#replay). Across 12
requests the 204 greedy choices and the digests of 50,657,280
finite logits matched. I checked the last prefill vector and
16 decode vectors per request. I used Porto at 32, 64 and
128 tokens and Queue at 64. I also accepted a raw text request
and rejected invalid IDs and empty input.

In one process I switched from B to R, changed lengths and text,
forced CPU and returned to B. I checked CPU startup, a hidden
Vulkan driver, an absent plugin and a test plugin that accepted
submission and rejected output. Both failure cases recovered
the current request and kept the next on CPU. I checked Rust
session reuse on a 64-token prompt and a separate text input.

I collected no new timing baseline in T5.36. The [earlier timings](../SSM9.md)
exclude service overhead. I have not tested other boards or
concurrent sessions. The private model, reference and generated
libraries stay outside the repository. See [NOTICE](../NOTICE).

To repeat the CLI check, create the stock length_oracle first.
From a fresh private directory under the same guard, use absolute
paths to this directory, the executable, model and oracle.

```sh
taskset -c 4-7 python3 -IB "$runtime/verify.py" "$bin" "$model" "$oracle" auto
```

Repeat with cpu and no-device in place of auto. For no-plugin
use a copy without mali.so. For reject-output replace only that
copy's plugin with a shared library exporting this test function.

```cpp
extern "C" int bonsai_submit(int,int,const void*,const void*,float *out) {
    return !out;
}
```

I built and ran the Bonsai target and the Rust session check on
the board. I also ran offline Cargo checks for the engine and
Bonsai binaries. I did not relink or deploy the HTTP server.
The first startup check expected all four cores after OpenMP
initialization. I moved it into the launcher because libgomp can
pin the main thread before the worker enters main. I sampled
each worker's allowed CPUs during the checks.

I used the [GGML notice](../NOTICE), the pinned tree's
nlohmann/json 3.12.0 header (MIT, Niels Lohmann 2013–2025)
and system OpenSSL for integrity checks. Keep upstream license
notices with any private build. I publish source and sanitized
checks only.
