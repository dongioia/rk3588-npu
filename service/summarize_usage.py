#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Aggregate per-request token accounting over one batch of ten requests.

Reads JSONL on stdin: one object per line, in the per-request shape emitted
by check_usage.py (top-level request, prompt_tokens, completion_tokens,
cached_tokens, uncached_tokens). Requires exactly ten lines whose request
fields run 1..10 in order, each with the four token counts as non-negative
integers (booleans rejected) and cached_tokens + uncached_tokens == prompt_tokens.

On success prints one JSON object: requests plus the sums of the four token
fields. On any malformed, invalid, out-of-order or wrong-sized input it exits
1 with a stderr note carrying only the line number and the reason, never the
payload.
"""

import json
import sys


def die(reason):
    print("summarize_usage: " + reason, file=sys.stderr)
    raise SystemExit(1)


def reject_constant(name):
    raise ValueError("non-standard json constant " + name)


def as_int(obj, key, line):
    if key not in obj:
        die("line %d: missing %s" % (line, key))
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, int):
        die("line %d: %s is not an integer" % (line, key))
    if value < 0:
        die("line %d: %s is negative" % (line, key))
    return value


def main():
    expected = 0
    sums = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "uncached_tokens": 0,
    }
    lines = 0
    try:
        for lineno, raw in enumerate(sys.stdin, start=1):
            lines = lineno
            if not raw.strip():
                die("line %d: blank line" % lineno)
            expected += 1
            try:
                doc = json.loads(raw, parse_constant=reject_constant)
            except (ValueError, RecursionError):
                die("line %d: invalid json" % lineno)
            if not isinstance(doc, dict):
                die("line %d: not a json object" % lineno)

            request = doc.get("request")
            if isinstance(request, bool) or not isinstance(request, int):
                die("line %d: request is not an integer" % lineno)
            if request != expected:
                die("line %d: request out of order" % lineno)

            prompt = as_int(doc, "prompt_tokens", lineno)
            completion = as_int(doc, "completion_tokens", lineno)
            cached = as_int(doc, "cached_tokens", lineno)
            uncached = as_int(doc, "uncached_tokens", lineno)
            if cached + uncached != prompt:
                die("line %d: cached_tokens + uncached_tokens != prompt_tokens"
                    % lineno)

            sums["prompt_tokens"] += prompt
            sums["completion_tokens"] += completion
            sums["cached_tokens"] += cached
            sums["uncached_tokens"] += uncached
    except OSError:
        die("stdin unreadable")

    if lines != 10:
        die("expected exactly 10 request lines")

    out = {"requests": 10}
    out.update(sums)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
