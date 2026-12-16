# First text and completion time on eight application prompts

I joined the [CPU and original Rocket run](resident-http.json) with
[automatic tail selection](auto-tail.json) using the same input IDs.
The [HTTP timings](auto-http.json) come from that automatic-policy run.
The two Rocket configurations returned identical text and token counts on
all eight prompts. CPU Q8 and Rocket W4A8 returned identical text, token
counts and finish reasons in five cases.

| Case | Input IDs | First text CPU / auto (s) | Total CPU / auto (s) | Same response |
|---|---:|---:|---:|---|
| Italian | 29 | 1.46 / 1.02 | 3.38 / 2.01 | No |
| Shell | 30 | 1.57 / 1.02 | 1.81 / 1.16 | Yes |
| Code | 34 | 1.71 / 1.02 | 2.92 / 1.75 | Yes |
| Review | 30 | 1.57 / 1.02 | 2.29 / 1.46 | Yes |
| Summary | 34 | 1.71 / 1.03 | 2.91 / 2.03 | No |
| JSON | 28 | 1.33 / 1.00 | 2.78 / 3.22 | No |
| Dialogue | 47 | 2.26 / 1.10 | 2.97 / 1.54 | Yes |
| Long context | 1,229 | 51.70 / 15.87 | 52.48 / 16.32 | Yes |

Rocket delivered the first text earlier on all eight. In the five matched
cases the CPU took 1.56 to 3.21 times as long to finish. JSON is a useful
counterexample to a blanket latency claim. Rocket generated 16 tokens
versus seven and missed the bare JSON constraint. These are single requests
from separate boots on the same board. The comparison includes model format
and runtime differences. It cannot establish a typical speedup.

I also selected the 12 [Rocket cache pairs](cache-sweep.json) using the
explicit policy that matches the automatic cutoff for each tail length.
Reusing 128 IDs saved 1,119 jobs in each pair and a median of 1.275 seconds
to first text. These are within-Rocket measurements.

Run `python3 service/compare_auto_http.py` from the repository root.
It checks prompt hashes, response matches and cache controls. The interval
after first text includes stream completion and is not a token rate.
