# Matching Rocket interrupts to fences on the ROCK 5B+

I matched 2,000 serialized INT4 jobs across two simultaneous observers.
The interval from hard IRQ entry to the scheduler's finished fence
had a median of **4.375 µs** in the N4C probe log and **4 µs** in
the tracefs text. The median of the paired differences was −83 ns
(tracefs minus probe). Subtracting the two medians gives a different
number. I use the job IDs and event order to check attribution.
I would not use this run to claim a sub-microsecond improvement.

## Measurements

I report microseconds. [Full summaries](tile-trace.json) include
extremes, endpoint offsets and paired differences in nanoseconds.
The tracefs text has a 1 µs display step. An interval printed as
zero can contain work.

| Interval | N4C median | N4C p90 | tracefs median | tracefs p90 |
| --- | ---: | ---: | ---: | ---: |
| Queue push to scheduled fence | 7.583 | 8.750 | 8 | 9 |
| Scheduled fence to hard IRQ | 84.438 | 84.584 | 84 | 85 |
| Hard IRQ to threaded IRQ | 2.625 | 2.625 | 3 | 3 |
| Threaded IRQ to hardware completion marker | 1.458 | 1.459 | 1 | 1 |
| Hardware completion marker to finished fence | 0.583 | 0.584 | 1 | 2 |
| Hard IRQ to finished fence | 4.375 | 4.667 | 4 | 5 |

The scheduler run event precedes the kick. I matched the kick by
core, context and hardware fence sequence. The scheduled fence marker
comes after submission to hardware. Its interval to IRQ cannot give
the duration of arithmetic alone. The hardware completion marker
uses the job done callback in N4C and fence signaling in tracefs.

| Caller interval | N4C median µs | N4C p90 µs | Median paired difference µs |
| --- | ---: | ---: | ---: |
| ppoll entry to scheduled fence | 2.041 | 2.334 | +1.250 |
| Finished fence to wake | 0.875 | 0.875 | +0.125 |
| Wake to resume | 3.500 | 3.792 | −0.792 |
| Resume to ppoll exit | 0.584 | 0.875 | +1.125 |

All four caller intervals matched independently in 2,000 of 2,000
jobs. The sites differ. I paired pollwake with sched_waking, return
from schedule_hrtimeout_range with sched_switch, and the ppoll wrapper
with syscall events. The offsets can exceed a display step. I keep
each observer's endpoints separate. The intervals overlap, and
I did not measure the return to user code.

## Setup and checks

I used a separate RK3588 Linux v7.4-rc4 build from
`2b4535655f52662826231caa32b743c60d89b8f3` with FTRACE and
Rocket kick and IRQ tracepoints. The loop ran on CPUs 4–7 with
stock state1, performance governors and IRQs on CPU 7. I checked
the NPU at 1 GHz in three samples during the loop. The maximum
sampled temperature was 48.076 °C. Entry was 47.153 °C against
a same-boot idle reference of 48.076 °C (12 readings, maximum,
±2 °C admission window). This was a standalone run.

I used M4 K1792 N1024, one resident TILE0 program, one outstanding
job and a blocking wait per submit. Starting with unsigned 32-bit
seed 20261204, I advanced it by multiplying by 1664525 and adding
1013904223 modulo 2³². I used the top three bits minus four for
each value, filling A then B. I checked all 4,096 outputs against
the CPU before the timed sequence and again after its last job.
I did not read back the intermediate outputs.

The preliminary check and measured jobs produced 2,001 interrupts
(1,001, 1,000 and 0 across the three cores). I checked for lost
records and replayed the pairing offline. Both observers ran together.
I have no uninstrumented control for this build. I verified removal
of the observer and Rocket, restoration of CPU and IRQ settings and
a parked NPU at 200 MHz. This is a driver timing observation.
I did not measure prefill, decode, request latency or chained jobs.

After rebooting into S104-P, I checked the boot arguments, kernel
notes, CPU settings and all 20 protected files against the original
boot. I removed the temporary tracing slot and its modules after
matching both inventories to the staging receipt. I verified that
both directories were gone. The unloaded NPU clock read 750 MHz on
S104-P, the same as before the test.
