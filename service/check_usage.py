#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-request token accounting for non-streaming responses.

Reads JSONL on stdin: one response object per line, as emitted by the engine
(api.rs usage(): prompt_tokens, completion_tokens, total_tokens,
prompt_tokens_details.cached_tokens). Writes one JSON object per request.
Any malformed, incomplete or error response aborts with exit 1 and a
stderr note carrying only the line number and the reason, never the payload.
"""

import json
import sys


def die(reason):
    print("check_usage: " + reason, file=sys.stderr)
    raise SystemExit(1)


def as_int(obj, key, line):
    if key not in obj:
        die("line %d: missing %s" % (line, key))
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, int):
        die("line %d: %s is not an integer" % (line, key))
    if value < 0:
        die("line %d: %s is negative" % (line, key))
    return value


def check_doc(doc, line, request):
    if "error" in doc:
        die("line %d: server error response" % line)
    usage = doc.get("usage")
    if not isinstance(usage, dict):
        die("line %d: usage missing" % line)

    prompt = as_int(usage, "prompt_tokens", line)
    completion = as_int(usage, "completion_tokens", line)
    total = as_int(usage, "total_tokens", line)
    if total != prompt + completion:
        die("line %d: total_tokens != prompt_tokens + completion_tokens" % line)

    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        die("line %d: prompt_tokens_details missing" % line)
    cached = as_int(details, "cached_tokens", line)
    if cached > prompt:
        die("line %d: cached_tokens exceeds prompt_tokens" % line)

    return {
        "request": request,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "uncached_tokens": prompt - cached,
    }


def main():
    request = 0
    rows = []
    for line, raw in enumerate(sys.stdin, start=1):
        if not raw.strip():
            continue
        request += 1
        try:
            doc = json.loads(raw)
        except (ValueError, RecursionError):
            die("line %d: invalid json" % line)
        if not isinstance(doc, dict):
            die("line %d: not a json object" % line)
        rows.append(check_doc(doc, line, request))
    if request == 0:
        die("line 1: no responses on stdin")
    for row in rows:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
