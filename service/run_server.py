#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Start a single foreground model server on IPv4 loopback."""
import argparse
import json
import os
import sys
from pathlib import Path


def read_token_table(model):
    """Bring the token embeddings into the page cache.

    The engine maps them. Without this, a prompt waits for the disk at each token it uses for the first time:
    about 2 s for 512 tokens on a microSD card.
    """
    try:
        shards = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
        for name in sorted({shard for tensor, shard in shards.items() if "embed_tokens" in tensor}):
            with open(model / name, "rb", buffering=0) as file:
                while file.read(1 << 22):
                    pass
    except (OSError, ValueError, KeyError) as exc:  # slower first requests, nothing else
        print(f"token table not read ahead: {exc!r}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tune-cache", type=Path, help="existing engine tuning profile directory")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--draft", default=0, type=int, choices=(0, 1),
                        help="tokens proposed by the model's MTP block per step (default: 0)")
    parser.add_argument("--cpu-binary", type=Path, help="optional llama-server executable")
    parser.add_argument("--cpu-model", type=Path, help="matching CPU GGUF")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    if bool(args.cpu_binary) != bool(args.cpu_model):
        parser.error("provide both CPU paths")
    if args.cpu_binary:
        if not args.cpu_model.is_file() or not os.access(args.cpu_binary, os.X_OK):
            parser.error("invalid CPU executable or GGUF")
        if not os.access("/dev/accel/accel0", os.R_OK | os.W_OK):
            if args.draft:
                print("CPU fallback: --draft is ignored", file=sys.stderr, flush=True)
            binary = str(args.cpu_binary.absolute())
            argv = [binary, "--model", str(args.cpu_model.absolute()), "--host", "127.0.0.1",
                    "--port", str(args.port), "--ctx-size", "4096", "--threads", "4",
                    "--n-gpu-layers", "0", "--parallel", "1", "--no-webui", "--offline"]
            key = os.environ.get("OPEN_RKNPU_API_KEY")
            if key:
                os.environ["LLAMA_API_KEY"] = key
            try:
                os.execv(binary, argv)
            except OSError as exc:
                parser.error(str(exc))
        if os.environ.get("N4G_ROCKET") != "1" or not os.environ.get("ROCK_USEFUL_DEADLINE_NS"):
            parser.error("Rocket device available but guarded session missing")
    if not args.model.is_dir():
        parser.error("expected a model directory")
    binary = str(args.binary.absolute())
    argv = [binary, "--model", str(args.model.absolute())]
    if args.tune_cache is not None:
        if not args.tune_cache.is_dir():
            parser.error("expected a tuning cache directory")
        argv.extend(["--tune-cache", str(args.tune_cache.absolute())])
    # Prefill reads finished NPU results in place and runs its W8 layers on the NPU.
    for name, value in (("R05_PARTIAL_VIEWS", "1"), ("R05_FINAL_VIEWS", "1"), ("R05_W8_RESIDENT", "rocket")):
        os.environ.setdefault(name, value)
    if args.draft:
        argv.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.draft)])
        # Resident draft weights, joint two-row verification, grouped draft tasks,
        # verification pinned to its cores and waited on directly.
        for name, value in (("N4I_FP16", "B"), ("N4J_M2", "B"), ("N4O_FP16_FRAME", "1"),
                            ("N4P_W4_PIN", "1"), ("N4Q_DIRECT_WAIT", "1")):
            os.environ.setdefault(name, value)
    argv.extend(["serve", "--host", "127.0.0.1", "--port", str(args.port)])
    read_token_table(args.model)
    try:
        os.execv(binary, argv)
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
