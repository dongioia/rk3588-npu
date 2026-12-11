# 0001 — How the project is put together

Date: 2026-12-11.

Use cases come first, then the engine. Every use case runs mostly on
the NPU. The NPU holds one model at a time: a service keeps it
resident, swaps it on request and falls back to the CPU if the NPU is
missing or fails.

What follows from that:

- The service is a separate program from the engine, so the engine's
  license does not extend to the programs that use it.
- This repository holds status and measurements; components are pinned
  by commit in `components.yaml`.
