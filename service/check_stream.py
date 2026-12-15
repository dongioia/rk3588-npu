#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stream verification client for an OpenAI-compatible /v1/chat/completions endpoint.

Sends --count streaming requests (default 1) with a short fixed prompt and
verifies each response end to end:

  * HTTP status (any non-success or connection error fails the run);
  * SSE content type (text/event-stream);
  * strict UTF-8 on every raw line of the stream, keep-alive comments
    included: undecodable bytes fail the run instead of being replaced;
  * every ``data:`` line is valid JSON and a JSON object (each line is one
    chunk, the same parsing the engine's own tests use);
  * at least some text is received (non-empty delta content);
  * the stream terminates with the ``[DONE]`` marker; a stream that ends
    without it is reported as truncated;
  * with --expect, the text rebuilt from the deltas of each response must
    equal the expected string exactly.

The first failed request stops the run with exit code 1 and no traceback;
the run always reports how many requests completed.

This client verifies transport-level completeness only. It says nothing about
inference quality or about where the model ran.

Standard library only.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PROMPT = "Reply with the single word: ok"
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "mock"
DEFAULT_TIMEOUT = 120.0


class CheckError(Exception):
    """One failed check; the message is reported and the run stops."""


def build_payload(model):
    return {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
    }


def check_one(base_url, model, timeout, expect=None):
    """Send one streaming request and verify the full SSE response.

    Returns (chunks, text) on success; raises CheckError on the first
    failed check. When expect is given, the text rebuilt from the deltas
    must equal it exactly.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(build_payload(model)).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    # Loopback service: bypass any system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise CheckError("HTTP %s %s for %s" % (exc.code, exc.reason, url)) from exc
    except urllib.error.URLError as exc:
        raise CheckError("cannot reach %s (%s)" % (url, exc.reason)) from exc
    except OSError as exc:
        raise CheckError("connection to %s failed (%s)" % (url, exc)) from exc

    with response:
        content_type = response.headers.get("Content-Type", "")
        if content_type.split(";")[0].strip().lower() != "text/event-stream":
            raise CheckError(
                "expected Content-Type text/event-stream, got %r" % content_type
            )
        deadline = time.monotonic() + timeout
        chunks = 0
        pieces = []
        saw_done = False
        try:
            while True:
                if time.monotonic() > deadline:
                    raise CheckError(
                        "timeout: no response data within %s s" % timeout
                    )
                raw = response.readline()
                if not raw:
                    break
                try:
                    line = raw.decode("utf-8").strip()
                except UnicodeDecodeError as exc:
                    raise CheckError(
                        "stream is not valid UTF-8 at byte %d (%s)"
                        % (exc.start, exc.reason)
                    ) from exc
                if not line or line.startswith(":"):
                    continue  # blank line or SSE comment (keep-alive)
                if not line.startswith("data:"):
                    continue  # other SSE fields (event:, id:, retry:) not checked
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    saw_done = True
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise CheckError(
                        "invalid JSON in SSE data: %s" % exc
                    ) from exc
                if not isinstance(chunk, dict):
                    raise CheckError(
                        "SSE data is not a JSON object: %r" % payload[:120]
                    )
                if "error" in chunk:
                    raise CheckError(
                        "server sent an error chunk: %s"
                        % json.dumps(chunk["error"], ensure_ascii=False)[:200]
                    )
                chunks += 1
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta")
                    if isinstance(delta, dict):
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            pieces.append(piece)
        except OSError as exc:
            raise CheckError("read failed: %s" % exc) from exc

        if not saw_done:
            raise CheckError("stream ended without the [DONE] marker (truncated)")
        text = "".join(pieces)
        if not text:
            raise CheckError("stream completed but carried no text")
        if expect is not None and text != expect:
            raise CheckError(
                "text does not match --expect: got %r expected %r"
                % (text[:200], expect[:200])
            )
        return chunks, text


def positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("count must be a positive integer")
    if value < 1:
        raise argparse.ArgumentTypeError("count must be a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Send repeated streaming requests to /v1/chat/completions and verify "
            "each SSE stream is complete (HTTP, content type, strict UTF-8, "
            "JSON object chunks, received text, [DONE]); with --expect the "
            "rebuilt text must match exactly. The first error exits 1."
        )
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="service base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="model name sent in every request (default: %(default)s)",
    )
    parser.add_argument(
        "--count",
        type=positive_int,
        default=1,
        help="number of streaming requests; each must complete (default: %(default)s)",
    )
    parser.add_argument(
        "--expect",
        default=None,
        help=(
            "exact text each response must rebuild; compared verbatim "
            "(default: not compared)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="per-request timeout in seconds (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    completed = 0
    for index in range(1, args.count + 1):
        try:
            chunks, text = check_one(
                args.base_url, args.model, args.timeout, args.expect
            )
        except CheckError as exc:
            reason = str(exc)
        except Exception as exc:  # never leak a traceback: first error stops the run
            reason = "unexpected error %s" % exc
        else:
            completed += 1
            print(
                "request %d/%d ok: %d chunks, %d chars" % (index, args.count, chunks, len(text))
            )
            continue
        print(
            "request %d/%d failed: %s" % (index, args.count, reason),
            file=sys.stderr,
        )
        print(
            "completed %d/%d requests" % (completed, args.count),
            file=sys.stderr,
        )
        return 1
    print("completed %d/%d requests" % (completed, args.count))
    return 0


if __name__ == "__main__":
    sys.exit(main())