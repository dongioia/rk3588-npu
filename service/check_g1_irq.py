#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate G1 (draft 0): check a captured run record against its stderr log.

Reads two files given on the command line:
  process.json   the run record (return code, per-CPU IRQ deltas)
  stderr         the log of the same run (marker lines V10_N2_NATIVE, V812_GQA_COUNTS)

Exit 0 when every obligation below holds, exit 1 with a diagnostic line
per failed obligation on stderr. Unrecognised text in the log is ignored.

Obligations:
  rc == 0
  irq_per_cpu: exactly 8 values, each a plain non-negative integer (bool rejected)
  exactly one V10_N2_NATIVE line: master=1, jobs>0,
    0<=batched_jobs<=jobs, tasks>=jobs+batched_jobs, and batched_jobs==0
    iff tasks==jobs; all fields written as decimal integers
  exactly one V812_GQA_COUNTS line: submits=0, stages>=0, cpu=7
  CPU7 IRQ delta == jobs; IRQ delta of CPU0..CPU6 == 0
"""

import argparse
import json
import re
import sys

DEC = r"-?[0-9]+"

FAILURES = []


def fail(msg):
    FAILURES.append(msg)


def field(line, key, label):
    """Return the single decimal integer value of <key>=<int> on the line."""
    hits = re.findall(r"\b" + re.escape(key) + r"=(" + DEC + r")(?![0-9A-Za-z_.])", line)
    if len(hits) != 1:
        fail("%s: expected exactly one %s=<int> on the %s line, found %d"
             % (label, key, label, len(hits)))
        return None
    return int(hits[0])


def read_text(path, what):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError as exc:
        fail("%s: cannot read %s: %s" % (what, path, exc.strerror))
        return None


def as_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        fail("%s: %r is not a plain integer (bool/float rejected)" % (name, value))
        return None
    return value


def normalise_irq(raw):
    """Accept a list of 8 ints, or a mapping cpu index -> int."""
    if isinstance(raw, list):
        items = [(str(i), v) for i, v in enumerate(raw)]
    elif isinstance(raw, dict):
        items = []
        for k, v in raw.items():
            key = k if isinstance(k, str) else str(k)
            idx = re.fullmatch(r"(?:cpu)?([0-9]+)", key.strip())
            if not idx:
                fail("irq_per_cpu: bad CPU key %r" % (k,))
                continue
            items.append((idx.group(1), v))
    else:
        fail("irq_per_cpu: expected a list or object, got %s" % type(raw).__name__)
        return None

    if len(items) != 8:
        fail("irq_per_cpu: expected 8 entries, found %d" % len(items))
        return None

    deltas = [None] * 8
    for key, value in items:
        idx = int(key)
        if idx < 0 or idx > 7 or deltas[idx] is not None:
            fail("irq_per_cpu: unexpected or repeated CPU index %r" % key)
            return None
        n = as_int(value, "irq_per_cpu[%d]" % idx)
        if n is not None and n < 0:
            fail("irq_per_cpu[%d]: negative delta %d" % (idx, n))
            return None
        deltas[idx] = n
    if any(d is None for d in deltas):
        return None
    return deltas


def main(argv):
    ap = argparse.ArgumentParser(
        prog="check_g1_irq.py",
        description="G1 draft-0 IRQ gate: process.json plus the run's stderr log.")
    ap.add_argument("--process", metavar="PROCESS_JSON")
    ap.add_argument("--stderr", dest="stderr_path", metavar="STDERR_LOG")
    ap.add_argument("positional", nargs="*", metavar="FILE")
    ns = ap.parse_args(argv)

    process_path, stderr_path = ns.process, ns.stderr_path
    if not process_path or not stderr_path:
        rest = list(ns.positional)
        if process_path:
            rest.insert(0, process_path)
        if stderr_path:
            rest.append(stderr_path)
        if len(rest) != 2:
            fail("usage: check_g1_irq.py [--process PROCESS_JSON] "
                 "[--stderr STDERR_LOG] | check_g1_irq.py PROCESS_JSON STDERR_LOG")
            return 1
        process_path, stderr_path = rest

    record = None
    raw = read_text(process_path, "process.json")
    if raw is not None:
        try:
            record = json.loads(raw)
        except ValueError as exc:
            fail("process.json: invalid JSON: %s" % exc)

    if not isinstance(record, dict):
        if raw is not None:
            fail("process.json: expected a JSON object at top level")
    else:
        if "rc" not in record:
            fail("process.json: missing rc")
        else:
            rc = as_int(record["rc"], "rc")
            if rc is not None and rc != 0:
                fail("rc: expected 0, got %d" % rc)
        if "irq_per_cpu" not in record:
            fail("process.json: missing irq_per_cpu")

    deltas = None
    if isinstance(record, dict) and "irq_per_cpu" in record:
        deltas = normalise_irq(record["irq_per_cpu"])

    if record is None:
        deltas = None

    jobs = None
    log = read_text(stderr_path, "stderr log")
    if log is not None:
        lines = log.splitlines()
        v10 = [ln for ln in lines if re.search(r"\bV10_N2_NATIVE\b", ln)]
        v812 = [ln for ln in lines if re.search(r"\bV812_GQA_COUNTS\b", ln)]
        if len(v10) != 1:
            fail("V10_N2_NATIVE: expected exactly one line, found %d" % len(v10))
        if len(v812) != 1:
            fail("V812_GQA_COUNTS: expected exactly one line, found %d" % len(v812))

        if len(v10) == 1:
            ln = v10[0]
            master = field(ln, "master", "V10_N2_NATIVE")
            jobs = field(ln, "jobs", "V10_N2_NATIVE")
            tasks = field(ln, "tasks", "V10_N2_NATIVE")
            batched = field(ln, "batched_jobs", "V10_N2_NATIVE")
            if master is not None and master != 1:
                fail("master: expected 1, got %d" % master)
            if jobs is not None and jobs <= 0:
                fail("jobs: expected a positive integer, got %d" % jobs)
            if tasks is not None and tasks < 0:
                fail("tasks: expected a non-negative integer, got %d" % tasks)
            if batched is not None and batched < 0:
                fail("batched_jobs: expected a non-negative integer, got %d" % batched)
            if None not in (jobs, tasks, batched):
                if not 0 <= batched <= jobs:
                    fail("batched_jobs: expected 0<=B<=J, got B=%d J=%d"
                         % (batched, jobs))
                if tasks < jobs + batched:
                    fail("tasks: expected T>=J+B, got T=%d J=%d B=%d"
                         % (tasks, jobs, batched))
                if (batched == 0) != (tasks == jobs):
                    fail("tasks/batched_jobs: expected B==0 iff T==J, got "
                         "B=%d T=%d J=%d" % (batched, tasks, jobs))

        if len(v812) == 1:
            ln = v812[0]
            submits = field(ln, "submits", "V812_GQA_COUNTS")
            stages = field(ln, "stages", "V812_GQA_COUNTS")
            cpu = field(ln, "cpu", "V812_GQA_COUNTS")
            if submits is not None and submits != 0:
                fail("submits: expected 0, got %d" % submits)
            if stages is not None and stages < 0:
                fail("stages: expected a non-negative integer, got %d" % stages)
            if cpu is not None and cpu != 7:
                fail("cpu: expected 7, got %d" % cpu)

    if deltas is not None and jobs is not None and jobs > 0:
        if deltas[7] != jobs:
            fail("irq_per_cpu[7]: delta %d does not match jobs %d" % (deltas[7], jobs))
        for cpu in range(7):
            if deltas[cpu] != 0:
                fail("irq_per_cpu[%d]: expected 0, got %d" % (cpu, deltas[cpu]))
        if isinstance(record, dict) and "jobs" in record:
            own = as_int(record["jobs"], "process.json jobs")
            if own is not None and own != jobs:
                fail("jobs mismatch: process.json %d vs log %d" % (own, jobs))

    if FAILURES or deltas is None or jobs is None or jobs <= 0:
        if not FAILURES:
            fail("obligations unresolved: missing irq_per_cpu or positive "
                 "V10_N2_NATIVE jobs")
        for msg in FAILURES:
            sys.stderr.write("check_g1_irq: %s\n" % msg)
        return 1

    sys.stdout.write(
        "G1 OK: rc=0 jobs=%d irq_per_cpu=%s (cpu7 delta == jobs, cpu0-6 = 0)\n"
        % (jobs, ",".join(str(d) for d in deltas)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
