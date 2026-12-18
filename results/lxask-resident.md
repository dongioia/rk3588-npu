# lxask on four Cortex-A76 cores, 18 December 2026

I measured end-to-end command suggestion latency with the [official
1.5.18 executable and Round 4 Q4_K_M model](lxask-cpu-request.txt)
on the ROCK 5B+. I verified both SHA-256 digests before timing. That
read can warm the filesystem cache. The test used the ordinary S104-P
boot and lxask's own CPU backend. It does not measure Inkling MoE,
Rocket or Mali acceleration.

| Request | Fresh process, s | Resident, first pass, s | Resident, reverse pass, s |
|---|---:|---:|---:|
| show the current date | 6.686 | 6.024 | 0.959 |
| show disk space in human readable format | 7.015 | 1.288 | 1.340 |
| mostra i 5 processi che consumano più memoria | 8.510 | 2.842 | 2.016 |

All three passes produced the same respective strings, date, df -h,
and `ps -eo pid,comm,%mem --sort=-%mem | head -n 6`. I captured
stdout without running the suggested commands. These are three examples,
not an accuracy benchmark. The first resident request began as soon as
the socket appeared. It can include initialization. I timed the client
from launch through exit, excluding server launch. After six requests
the server reported 1,118,764 KiB RSS and CPU mask 4–7. I stopped it
after testing. The peak sampled temperature was 66.538 °C.

## Reproduction

Use an isolated home and runtime directory shared by both processes.
Set LXASK_UPDATE_CHECK=off, OMP_NUM_THREADS=4, OMP_THREAD_LIMIT=4,
OMP_PROC_BIND=close and OMP_PLACES='{4},{5},{6},{7}'. Use absolute
paths. Start with a separate process per prompt, then launch the
server once and issue client requests from a second shell.

```bash
taskset -c 4-7 "$exe" --threads 4 --model "$model" --no-rag --command-only "$question"
taskset -c 4-7 "$exe" --threads 4 --model "$model" --no-rag --serve --idle 1
taskset -c 4-7 "$exe" --no-rag --command-only "$question"
```

This [client revision](https://github.com/arxhr007/lxask/blob/5d72cf7d940beb508b0b0305ecb5d7a33241cba8/rust/crates/lxask/src/main.rs)
skips the local socket when the caller specifies model, index or thread
count. I excluded an initial run that reloaded the model for this reason.
