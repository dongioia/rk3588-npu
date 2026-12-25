#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time a fixed 512-token prompt and six chat requests against a streaming OpenAI-compatible server.

    speed.py --base-url http://127.0.0.1:8080 --out speed.json

The times are taken on the client. They start when the request is sent.
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
# SHA-256 of the 512 token ids, and of the text that Qwen3.5 4B W4A8 answers on the NPU.
PROMPT_SHA = "0741f361b9d90549d5c21869b12d7e3d2c72d92822aa8723ac417578f398d079"
ANSWER_SHA = "d1bb311dd5cd3014aa59b00fab6327e5061f06621de7f9f9c1a93bfd81aef6d5"


class Rejected(RuntimeError):
    """The server refused the request."""


def connect(base_url, timeout):
    url = urllib.parse.urlsplit(base_url)
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    return kind(url.hostname, url.port, timeout=timeout), url.path.rstrip("/").removesuffix("/v1")


def headers():
    key = os.environ.get("OPENAI_API_KEY")
    return {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}


def model_id(base_url):
    conn, prefix = connect(base_url, 30)
    conn.request("GET", prefix + "/v1/models", headers=headers())
    data = json.load(conn.getresponse())
    conn.close()
    return data["data"][0]["id"]


def stream(base_url, path, body, timeout=600):
    """One streamed request. First text and total are measured from the moment it is sent."""
    conn, prefix = connect(base_url, timeout)
    began = time.monotonic()
    conn.request("POST", prefix + path, json.dumps(body), headers())
    response = conn.getresponse()
    if response.status != 200:
        raise Rejected(f"HTTP {response.status}: {response.read(300).decode(errors='replace')}")
    text, finish, usage, done, times = "", None, {}, False, []
    for line in response:
        now = time.monotonic() - began
        if not line.strip() or line.startswith(b":"):
            continue
        if done or not line.startswith(b"data:"):
            raise ValueError("invalid event stream")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        event = json.loads(data)
        if "choices" not in event:
            raise ValueError("stream error: " + data.decode(errors="replace")[:200])
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            if "delta" in choice:
                delta = choice["delta"]
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            else:
                piece = choice.get("text") or ""
            if piece:
                times.append(now)
                text += piece
            finish = choice.get("finish_reason") or finish
    total = time.monotonic() - began
    conn.close()
    if not done or finish not in ("length", "stop") or not times:
        raise ValueError("truncated or empty stream")
    tokens = usage.get("completion_tokens")
    per_token = (times[-1] - times[0]) * 1000 / (tokens - 1) if tokens and tokens > 1 else None
    return dict(first_text_s=times[0], total_s=total, last_text_s=times[-1], text_events=len(times),
                tokens=tokens, decode_ms_per_token=per_token, finish=finish,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(), text=text)


def fixed_prompt(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPT_SHA:
        raise SystemExit(f"{path} is not the 512-token prompt (SHA-256 {PROMPT_SHA})")
    prompt, = json.loads(raw)
    return prompt


def requests_to_send(model, prompt):
    """(label, path, body): three times the fixed prompt, then the six chat requests."""
    if prompt is not None:
        for n in (1, 2, 3):
            yield f"prompt512-{n}", "/v1/completions", dict(
                model=model, prompt=prompt, temperature=0, seed=42, stream=True,
                max_tokens=129, cache_prompt=False, stream_options=dict(include_usage=True))
    for item in json.loads((HERE / "requests.json").read_text(encoding="utf-8"))["chat"]:
        yield item["name"], "/v1/chat/completions", dict(
            model=model, messages=[dict(role="user", content=item["content"])], temperature=0,
            seed=42, stream=True, max_tokens=128, cache_prompt=False, enable_thinking=False,
            rocket_batch_tail="auto", stream_options=dict(include_usage=True))


def measure(base_url, out, prompt=None, model=None, extra=None, timeout=600):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists. A measurement is not resumed: choose a new name.")
    model = model or model_id(base_url)
    result = dict(records=[], skipped=[])
    for label, path, body in requests_to_send(model, prompt):
        body.update(extra or {})
        body = {k: v for k, v in body.items() if v is not None}
        try:
            record = dict(label=label, **stream(base_url, path, body, timeout))
        except Rejected as e:
            if not label.startswith("prompt512"):
                raise
            # Not every server takes token ids as a prompt.
            result["skipped"].append(dict(label=label, reason=str(e)))
            print(label, "skipped:", e)
        else:
            result["records"].append(record)
            per_token = record["decode_ms_per_token"]
            print(f"{label:18s} first text {record['first_text_s']:.3f} s  total {record['total_s']:.3f} s  "
                  f"{'-' if per_token is None else f'{per_token:.1f}'} ms/token  "
                  f"{record['tokens']} output tokens", flush=True)
            if label.startswith("prompt512"):
                record["reference_text"] = record["text_sha256"] == ANSWER_SHA
                print("  same text as the NPU reference:", "yes" if record["reference_text"] else "NO")
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True, help="for example http://127.0.0.1:8080")
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-prompt512", action="store_true", help="send the six chat requests only")
    parser.add_argument("--model", help="default: the first model of /v1/models")
    parser.add_argument("--extra", type=json.loads, default={}, help="JSON object merged into each request")
    parser.add_argument("--timeout", type=float, default=600)
    a = parser.parse_args(argv)
    prompt = None if a.no_prompt512 else fixed_prompt(HERE / "prompt512.json")
    measure(a.base_url, a.out, prompt, a.model, a.extra, a.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
