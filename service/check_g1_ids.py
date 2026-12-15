# SPDX-License-Identifier: MIT
"""Compare a reference id list with the single sample of a G1 result file.

Checks draft == 0 and exact equality of committed_ids and emitted_ids with
the reference passed on the command line. No realignment, no hardcoded ids.
First error or malformed input exits 1 with a diagnostic on stderr.
"""
import json
import sys


def fail(msg):
    print("check_g1_ids: " + msg, file=sys.stderr)
    raise SystemExit(1)


def reject_constant(name):
    raise ValueError("non-standard JSON constant: " + name)


def int_list(value, name):
    if not isinstance(value, list) or not value:
        fail(name + ": expected a non-empty list, got " + type(value).__name__)
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, int):
            fail(name + ": element " + str(i) + " is " + repr(v)
                 + ", expected a non-negative integer")
        if v < 0:
            fail(name + ": element " + str(i) + " is " + repr(v)
                 + ", expected a non-negative integer")
    return list(value)


def main():
    if len(sys.argv) != 3:
        fail("usage: check_g1_ids.py <reference.json> <result.json>")
    try:
        reference = json.loads(open(sys.argv[1], encoding="utf-8").read(),
                               parse_constant=reject_constant)
        result = json.loads(open(sys.argv[2], encoding="utf-8").read(),
                            parse_constant=reject_constant)
    except (OSError, ValueError) as exc:
        fail("input not readable as JSON: " + str(exc))
    reference = int_list(reference, "reference")
    if not isinstance(result, dict):
        fail("result: expected an object, got " + type(result).__name__)
    samples = result.get("samples")
    if not isinstance(samples, list) or len(samples) != 1:
        fail("result.samples: expected exactly one sample")
    sample = samples[0]
    if not isinstance(sample, dict):
        fail("result.samples[0]: expected an object")
    for key in ("emitted_ids", "committed_ids", "draft"):
        if key not in sample:
            fail("result.samples[0]: missing " + key)
    emitted = int_list(sample["emitted_ids"], "emitted_ids")
    committed = int_list(sample["committed_ids"], "committed_ids")
    draft = sample["draft"]
    if isinstance(draft, bool) or not isinstance(draft, int):
        fail("draft: expected the integer 0")
    if draft != 0:
        fail("draft is " + str(draft) + ", expected 0")
    if emitted != reference:
        fail("emitted_ids differ from the reference ("
             + str(len(emitted)) + " vs " + str(len(reference))
             + " ids)")
    if committed != reference:
        fail("committed_ids differ from the reference ("
             + str(len(committed)) + " vs " + str(len(reference))
             + " ids)")
    print("ok: " + str(len(reference)) + " ids match the reference, draft 0")


main()
