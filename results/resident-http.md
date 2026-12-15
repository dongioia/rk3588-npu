# Resident HTTP inference on the ROCK 5B+

On 15 December 2026 I measured a median of **24.48 s with Rocket and
52.50 s with llama.cpp on CPU** for a 512-token input and 129 generated
tokens. The CPU answered all seven short prompts faster. Both services
recovered the code word from the 1,229-token prompt, where Rocket took
26.42 s and the CPU took 52.48 s.

## Warm G1 requests

I excluded one warmup on each backend. Each cell gives the median of
three runs followed by the observed range. All runs used the full input.

| Client measurement | CPU Q8_0 | Rocket W4A8 |
|---|---:|---:|
| First nonempty text (s) | 21.057 (20.940–21.078) | 5.580 (5.549–5.601) |
| Complete stream (s) | 52.498 (52.470–52.564) | 24.480 (24.317–24.569) |
| Time after first text / 128 (ms) | 245.98 (245.63–246.32) | 147.65 (146.63–148.19) |
| Process CPU time (s) | 199.48 (199.38–199.82) | 22.57 (22.49–22.59) |

Client time includes HTTP and stream handling. The last interval includes
stream closure and assumes one token in the first text chunk. The CPU
server reported prompt processing separately. I have no equivalent
server-side prefill timer for Rocket in this run.

Each backend returned stable text across repeats. Rocket matched all 129
native reference IDs every time. Retokenizing the CPU text gave 129 IDs
with the first difference at position 26. The timing ratio describes two
deployed configurations with different engines, quantization and outputs.
It cannot isolate the accelerator's contribution.

## Additional prompts

One observation per case. Output counts can include EOS. See the
[answers and timings](resident-http.json) and [input builder](../service/resident_workloads.py).

| Case | Input | Output CPU / Rocket | CPU s | Rocket s |
|---|---:|---:|---:|---:|
| Italian | 29 | 9 / 8 | 3.38 | 5.72 |
| Shell suggestion | 30 | 2 / 2 | 1.81 | 4.70 |
| Code | 34 | 6 / 6 | 2.92 | 5.65 |
| Review | 30 | 4 / 4 | 2.29 | 4.83 |
| Summary | 34 | 6 / 8 | 2.91 | 5.93 |
| JSON | 28 | 7 / 16 | 2.78 | 6.35 |
| Conversation | 47 | 4 / 4 | 2.97 | 7.23 |
| Long context | 1,229 | 4 / 4 | 52.48 | 26.42 |

The CPU gave a three-word summary when asked for four. Rocket gave four
words but fenced its JSON in Markdown. A strict JSON parser would reject
that response. Both returned the expected command, Python expression,
exception name and code words. I treated commands and code as text.

The Rocket worker processes full groups of 128 and consumes remaining
tokens one at a time. On every short request the native job count equals
516 times (input plus output minus one). The shell case took 15,996 jobs
for 30 input tokens and two output tokens. I would test smaller prefill
batches next, checking IDs and latency around the 128-token boundary.

## Conditions and limits

I used the same boot of 7.4.0-rc4-npu-repo, CPU performance governor,
stock idle policy, four inference threads and context 4096. CPU ran first
on cores 4–7 before binding Rocket. I then ran the accelerator at 1 GHz.
The order was fixed. Both servers received the same token arrays via
loopback POST /v1/completions, seed 42, temperature zero, streaming,
cache_prompt false, no draft and no prompt lookup. I used the CPU server's
tokenizer for the eight additional Qwen-formatted prompts.

- [CPU binary and GGUF hashes](service-cpu-loopback.txt), llama.cpp
  5f436dd, one slot, four batch threads, cache RAM disabled.
- [Rocket server and reference hashes](service-native.txt), server
  51378436, three cores. I recorded 474,327 native jobs and exactly
  474,327 interrupts on CPU 7. No model reload during the sequence.
- Both thermal monitors peaked at 73 °C. Maximum process RSS sampled
  at request boundaries was 8.82 GiB on CPU and 7.72 GiB on Rocket.
  These samples exclude unaccounted device memory.
- Startup to readiness took 5.80 s on CPU and 85.55 s on Rocket.
  I hashed the CPU weights before starting the process. The two
  readiness checks differ and the filesystem caches were uncontrolled.
  Warmup took another 52.06 s and 54.81 s respectively.
- The supervisor restored CPU settings and parked the accelerator at
  200 MHz. After returning to the original kernel I reviewed one early
  audit suppression notice and checked that boot again successfully.

## Historical references

I checked the same 512 input and 129 output IDs in the archived BSP
reports. The median internal decode time was 111.65 ms per token without
MTP and 80.67 ms with MTP, three runs each. Those measurements excluded
HTTP. I did not rerun the BSP or test MTP in the current server.

The archived WikiText evaluation covered 8,160 targets across 32 windows.
Perplexity was 8.1561 on CPU Q8_0, 8.2855 on CPU Q4_0 and 8.5688 on the
BSP W4A8 engine. I have no perplexity or cross-backend KL measurement
for the current Rocket service. The short answers do not establish parity.

## Recheck

    python3 -IB service/report_resident.py results/resident-http.json

For a new supervised run, pass the service PID, port, model name, a local
G1 fixture with the recorded SHA-256, and an unused inputs filename to
service/resident_workloads.py. Use --tokenize on the CPU server, then reuse
that file on Rocket without --tokenize. The client records HTTP results
and process samples. Hardware admission, deadlines, job and interrupt
counters, and restoration belong to the separate board supervisor.
