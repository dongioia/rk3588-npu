# SPDX-License-Identifier: MIT
"""Verify repeated JSON chat responses from a local service."""
import argparse
import http.client
import ipaddress
import json
import math
import sys
import urllib.parse

PROMPT = "Reply with the single word: ok"
MAX_RESPONSE = 4 * 1024 * 1024


def endpoint(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "http" or parsed.username is not None
            or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
        raise ValueError("expected an HTTP loopback origin")
    host = parsed.hostname
    if host == "localhost":
        host = "127.0.0.1"
    if not host or "%" in host or not ipaddress.ip_address(host).is_loopback:
        raise ValueError("loopback required")
    return host, parsed.port


def check_one(address, model, timeout, expect):
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": PROMPT}]})
    conn = http.client.HTTPConnection(*address, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Accept": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                raise ValueError("expected HTTP 200 application/json")
            data = response.read(MAX_RESPONSE + 1)
            if len(data) > MAX_RESPONSE or response.length:
                raise ValueError("oversized or truncated response")
    finally:
        conn.close()
    doc = json.loads(data.decode("utf-8"))
    if not isinstance(doc, dict) or "error" in doc:
        raise ValueError("invalid response or server error")
    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("missing first choice")
    message = choices[0].get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text:
        raise ValueError("missing text")
    if expect is not None and text != expect:
        raise ValueError("response differs from --expect")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="mock")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--expect")
    args = parser.parse_args(argv)
    completed = 0
    try:
        if args.count < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("count and timeout must be positive and finite")
        address = endpoint(args.base_url)
        for _ in range(args.count):
            check_one(address, args.model, args.timeout, args.expect)
            completed += 1
    except (ValueError, OSError, http.client.HTTPException, OverflowError, RecursionError) as exc:
        print(f"completed {completed}/{args.count} requests: {exc}", file=sys.stderr)
        return 1
    print(f"completed {completed}/{args.count} requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
