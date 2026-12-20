# Reusing paired GGUF weights on Mali

I tested the [private backend](REQUESTS.md)
on one ROCK 5B+ with S104-P, four A76s at 2.4 GHz, Mali-G610
at 1 GHz and Rocket unloaded. I used two texts and three timed
runs per text after warm-up. C runs GGML on CPU. S copies packed
weights on each decode step. R reuses mapped Vulkan regions.
I kept prefill on CPU. These are means in milliseconds. CPU time
sums all threads. The last column gives the whole-request wall
range. The linked records include checks and individual times. I report the sample standard deviations by text with [the analyzer](analyze_requests.py).

| Model | Path | Prefill | Decode | Request | CPU prefill | CPU decode | CPU request | Request range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [lxask Q4_K_M](requests_lxask.txt) | C | 3186.98 | 380.58 | 3578.82 | 12696.35 | 1492.78 | 14216.27 | 3469–3687 |
| lxask | S | 3187.52 | 3356.77 | 6555.55 | 12698.26 | 3880.83 | 16606.64 | 5998–7110 |
| lxask | R | 3186.95 | 2888.38 | 6086.57 | 12696.74 | 3413.68 | 16138.51 | 5600–6576 |
| [Qwen3.5 4B Q8_0](requests_qwen.txt) | C | 3171.46 | 3779.96 | 6966.90 | 12607.53 | 14906.02 | 27564.80 | 6952–6979 |
| Qwen3.5 4B Q8_0 | S | 3171.33 | 10165.94 | 13352.75 | 12607.24 | 13917.44 | 26572.94 | 13325–13394 |
| Qwen3.5 4B Q8_0 | R | 3171.56 | 4721.95 | 7909.01 | 12607.14 | 8624.61 | 21280.69 | 7885–7937 |
| [Gemma 3 4B IT Q8_0](requests_gemma.txt) | C | 2810.12 | 3333.85 | 6166.57 | 11172.01 | 13154.85 | 24380.88 | 6074–6271 |
| Gemma 3 4B IT Q8_0 | S | 2808.48 | 8217.46 | 11048.60 | 11171.31 | 12190.33 | 23417.22 | 10948–11146 |
| Gemma 3 4B IT Q8_0 | R | 2808.47 | 4060.68 | 6891.83 | 11169.84 | 8258.21 | 19482.42 | 6691–7344 |
| [Inkling Unsloth](requests_unsloth.txt) | C | 10252.72 | 4889.15 | 15166.26 | 40786.38 | 19263.48 | 60090.84 | 14739–15591 |
| Inkling Unsloth | S | 10248.43 | 6389.26 | 16662.13 | 40774.22 | 19561.78 | 60376.62 | 16231–17090 |
| Inkling Unsloth | R | 10250.38 | 5386.66 | 15661.49 | 40780.64 | 18616.07 | 59437.42 | 15220–16114 |
| [Inkling ISTA mixed](requests_ista-mixed.txt) | C | 11791.66 | 5018.44 | 16834.50 | 46917.97 | 19770.01 | 66728.48 | 16334–17341 |
| Inkling ISTA mixed | S | 11788.11 | 8877.65 | 20690.15 | 46904.06 | 22113.79 | 69058.23 | 20191–21195 |
| Inkling ISTA mixed | R | 11787.84 | 7074.52 | 18886.81 | 46900.15 | 20343.62 | 67284.40 | 18388–19387 |

I kept lxask on CPU. Reusing 505,774,080 bytes across 28 gate
and up pairs saved 469 ms per request over S. It still cost
2.51 seconds more than C and used 13.5% more CPU time. My
99 and 102 token prompts took six and eight decode steps to
finish. All 7,292,928 FP32 logits per timed variant matched C
byte for byte, as did the choices and text. I checked CPU recovery
on a rejected GPU result and on the following request. My
[earlier Rocket path](../../lxask/PAIRED.md)
still needs the A76s to finish the projections and run the rest
of the graph. I left the service unchanged.

On Qwen3.5 I reused 2,548,039,680 bytes for 32 gate/up and
24 QKV/gate pairs. I measured 44 and 43 input tokens and 16
decode steps each. R cut whole-request CPU time by 22.80%
compared with C but took 13.52% longer. Against S it cut
elapsed time by 40.77%. I verified all 25,328,640 FP32 logits
per timed variant, the choices, the text and both recovery runs.
I kept C for latency and R as an experiment for reducing CPU time.

Gemma used 34 gate/up pairs and 2,005,401,600 resident bytes.
For 45 and 48 prompt tokens plus 16 decode steps I saw 20.09%
less CPU time and 11.76% more elapsed time with R than with C.
R saved 37.62% of elapsed time over S. All 26,745,216 FP32
logits per timed variant, choices and answers matched. I also
verified recovery and the following CPU request. I kept C as
the default.

I ran Inkling 2 Mini Unsloth UD-IQ3_XXS with 46 and 50 input
tokens and 16 decode steps. Each step visited 30 Q8_0 pairs
on Mali and six pairs on CPU. I reused 191,102,976 bytes across
the repeated layers. Compared with C, R saved 1.09% CPU time
but added 3.27% elapsed time. I kept C. All 20,405,916 FP32
logits per timed variant, token IDs and text matched. CPU recovery
passed. I discarded an earlier run when the frequency sampler
missed its two-second limit during file loading.

I used Inkling 2 Mini ISTA IQ3_S with the same 46 and 50 token
inputs and 16 decode steps. I reused 424,673,280 bytes across
48 visits to 24 physical pairs per step. R saved 8.72% elapsed
time over S. It cost 12.19% more time and 0.83% more CPU time
than C. All 20,405,916 FP32 logits per timed variant matched
the reference along with the choices, text and recovery tests.
I kept C. See the [mixed-format kernel](REQUESTS.md#mixed-inkling-projections).
