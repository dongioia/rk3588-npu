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

The NPU needs a prepared board: the patched driver, fixed clocks and a
limit on time, heat and memory. `rocket_session.py` does this and runs the
launcher as a normal user. It must start as root.

```sh
sudo python3 service/rocket_session.py --user "$USER" \
  --binary engine/build/target/release/open_rknpu2_lm_infer \
  --model models/qwen35-it-en --tune-cache service/plans/recalibrated
```

It does these steps in order:

1. Loads Rocket, turns on `rocket_batch_submit` and checks that the driver has
   batched submission and a 1 GHz operating point.
2. Sets the CPU governors to performance, the three NPU interrupts to core 7
   and the NPU clock to 1 GHz.
3. Opens `/dev/cpu_dma_latency` and starts the server on 127.0.0.1 as the
   user you name.
4. Checks every second for 80 °C, less than 2 GiB of available memory or a
   new kernel message about an NPU fault. It then stops the server.
5. At the end, on Ctrl-C, when the terminal closes or after `--hours` (8 by
   default), it stops the server, sets the NPU to 200 MHz and restores the
   governors and interrupts.

Only one session can run at a time. Your user needs access to
`/dev/accel/accel0`, usually through the `render` group. `sudo` removes
`OPEN_RKNPU_API_KEY` from the environment, so the server would start without
a key. Pass it with `sudo --preserve-env=OPEN_RKNPU_API_KEY`.

After an NPU fault, reboot before the next session. If the tool prints
`Not restored`, reboot too. The driver stays loaded after a session. Other
programs must not use the NPU meanwhile.

`plans/recalibrated` holds the execution plans for my
[recalibrated weights](https://huggingface.co/dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN)
and `plans/published` those for the checkpoint of happyme531.
A plan belongs to one set of weights. The server does not start with the
wrong folder.

The systemd user unit above does not prepare the board. If the accelerator
is accessible, the launcher refuses to start without the settings that the
session tool passes.

I use the adapter backend, chunk 128, context 4096, one prefill microbatch,
four CPU threads, CPU mask 0xf0 and three NPU cores. Drafting is off by
default. The worker takes the board lock before opening Rocket and releases
it after unloading the model. Keep `--validate-ids` off
for private prompts. It logs generated token IDs for reference checks.

Before it starts listening, the worker runs a short warm-up. It creates
every device plan that later requests use and checks the first target
results against the CPU. The `ROCKET_WARMUP` lines on standard error report
it. A failed check ends the process. After a device error the worker stays
parked and never starts listening. End the session with Ctrl-C.

The server handles one generation at a time. Send the conversation history
with each chat request. To reuse live state, request cache_prompt explicitly.
A partial match triggers a fresh prefill. Cancellation invalidates the
saved prefix. The launcher does not replay a failed request on CPU.

## CPU wakeup latency

When a CPU core sleeps deeply, it takes longer to notice that an NPU job
has finished. During a request the worker asks the kernel for a wakeup
latency of at most 100 us, and withdraws the request at the end. Set
`RK_CPU_LATENCY_US=off` to keep the normal idle policy.

The kernel interface is `/dev/cpu_dma_latency`, which only root can open by
default. The session tool opens it and passes the descriptor on, so the
device permissions stay as they are. A system unit can do the same:

    [Service]
    User=inference
    OpenFile=/dev/cpu_dma_latency:cpu-latency
    Environment=RK_CPU_LATENCY_FD=3

If the worker has no access, it prints `ROCKET_CPU_LATENCY unavailable`
and continues at the normal speed. [Measurements](../results/service-latency.md)

## Time to first token

The launcher reads the table of token embeddings once before it starts the
engine. The engine maps this table, and from a microSD card the first long
prompt would wait about 2 s for it.

The launcher turns on three prefill settings. `R05_PARTIAL_VIEWS=1` and
`R05_FINAL_VIEWS=1` let the CPU read finished NPU results in place instead
of copying them first. `R05_W8_RESIDENT=rocket` runs the W8 layers of a
128-token block on the NPU instead of the CPU. The warm-up compares the
first reads in place with copied results, and the first W8 results with an
exact CPU calculation. Set a variable to `0` to turn it off.

## Output head in two passes

Every token ends with a product between the last hidden state and 248,320
rows of 8-bit weights, 636 MB to read from memory. The session tool sets
`RK_HEAD_CANDIDATES=256`: the NPU ranks the whole vocabulary with a 4-bit
copy of those weights, half the size, and the CPU then computes the exact
8-bit score of the best 256 tokens. The engine derives the 4-bit copy while
it loads, in about 3 s. It keeps the 8-bit rows too, but free memory
hardly changed on my board: 8,204 MiB available instead of 8,229.

The best 256 tokens get the same scores as with the 8-bit head, bit for
bit. All other tokens keep a 4-bit score below them. Greedy and top-k
requests therefore give the same text, as long as their tokens are among
the 256. At the end of a session the engine prints how deep in the 4-bit
ranking it found them (`HEAD_TWO_PASS`). Sampling without `top_k` sees
slightly different odds for unlikely tokens. Perplexity needs the 8-bit
head, and the engine refuses to compute it with this one.

`--head-candidates 0` goes back to the 8-bit head on the NPU.
[Measurements](../results/service-latency.md)

## One draft token

`--draft 1` lets the model's own MTP block propose one token per step. The
target model then checks two tokens together. The option needs a checkpoint
with the MTP weights and a kernel with patches 0017 and 0018. The launcher
sets the engine variables that this path needs. The CPU fallback ignores
the option.

The gain depends on how often the proposals are accepted. A rejected
proposal costs time and yields nothing.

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
