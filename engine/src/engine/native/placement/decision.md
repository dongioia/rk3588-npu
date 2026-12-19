# Offline placement checks

I use decision.py to rule out slow schedules and to review complete
measurements before changing defaults. It does not change model execution.

The finish function accepts nodes in dispatch order. Each node has a
unique name, the resources it occupies, its predecessors and its
duration in milliseconds under the intended load. Use one resource
per independent queue or worker. A copy using a CPU worker is its own
node. Shared DRAM contention changes the measured duration. Treating
DRAM as one exclusive resource would prevent useful overlap.

The review function takes one scenario per held-out text, shape,
model revision and cache state. Use the same input IDs and number of
steps across all three paths. Set metric to prefill or decode before
measuring. Supply two matched observations per block from balanced
ABBA and BAAB runs. Each observation contains stock, cpu and candidate
objects with positive prefill, decode and total milliseconds. The caller
must verify the prerequisites in the [test fixture](test_decision.py)
from the raw evidence. The function cannot verify hardware or logits.

For each control I calculate the median paired time ratio and resample
whole blocks 2,000 times. Eligibility requires 30 pairs, a reduction
of at least 5%, a positive lower bound on that reduction and at most
2% regression on the other phase and the total p95. I also require the
upper bootstrap bound on the p95 ratio to be at most 1.02. This last
check keeps uncertain tails experimental. All intended scenarios must
pass separately before deployment. No current Bonsai or Vulkan pilot
meets the sample requirement.

Run python3 -B test_decision.py here. The data in those tests are
synthetic. For a real comparison run python3 decision.py scenario.json.
