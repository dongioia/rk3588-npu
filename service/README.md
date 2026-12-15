# Running the local service

I use a single server on IPv4 loopback. The launcher replaces itself
with the selected worker, so systemd tracks the actual server process.

## CPU fallback at startup

I tested the user unit on a ROCK 5B+ without an accelerator device.
Install the unit in ~/.config/systemd/user/ and put absolute paths in
~/.config/rk3588-inference.env. A sample configuration follows.

    LAUNCHER=/opt/rk3588-npu/service/run_server.py
    ENGINE=/opt/rk3588-npu/bin/open_rknpu2_lm_infer
    MODEL=/opt/models/qwen35-w4a8
    CACHE=/opt/models/tune-cache
    CPU_SERVER=/opt/llama.cpp/build/bin/llama-server
    GGUF=/opt/models/Qwen3.5-4B-Q8_0-e87f176.gguf
    PORT=8080

Use a private environment file. Set OPEN_RKNPU_API_KEY if you need
authentication. The CPU server receives the key through LLAMA_API_KEY.

    systemctl --user daemon-reload
    systemctl --user start rk3588-inference.service
    systemctl --user status rk3588-inference.service
    systemctl --user stop rk3588-inference.service

With both CPU paths supplied, the launcher selects llama-server when
the accelerator is missing or inaccessible. It uses four CPU threads,
one slot and no GPU layers. The CPU and Rocket weights use different
formats. See ../results/service-cpu-loopback.txt for the tested build.

## Rocket

I run the accelerator under a separate, time-limited hardware supervisor.
The user unit above cannot configure clocks, bind a driver or authorize
an accelerator session. If the device is accessible, the launcher with
CPU fallback requires the supervised Rocket environment and fails closed
without it. A deadline must come from the supervisor's monotonic clock.

I use the adapter backend, chunk 128, context 4096, one prefill microbatch,
four CPU threads, CPU mask 0xf0, three NPU cores and no draft. The worker
takes the board lock before opening Rocket and releases it after unloading
the model. The tuning cache must already exist. Keep RK_VALIDATE_IDS unset
for private prompts. It logs generated token IDs for reference checks.

The server handles one generation at a time. Send the conversation history
with each chat request. To reuse live state, request cache_prompt explicitly.
A partial match triggers a fresh prefill. Cancellation invalidates the
saved prefix. The launcher does not replay a failed request on CPU.

## Short prompts

On the Rocket server I use `"rocket_batch_tail": "auto"` to process
a remainder of seven or more tokens as a padded matrix. The server
counts tokens after any confirmed prefix reuse. The setting is optional.
Omitting it keeps the original single-token treatment of partial blocks.
For example, the following request assumes an isolated local server
without API-key authentication and a valid model name in MODEL.

```sh
curl -fsS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of Italy is\",\"max_tokens\":8,\"temperature\":0,\"rocket_batch_tail\":\"auto\"}"
```

See the [selection checks](../results/auto-tail.md). Keep
`RK_G1_TRACE` unset for everyday use. It records model state and
requires a dedicated validation fixture.
