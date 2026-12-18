# SPDX-License-Identifier: MIT
"""Evaluate the effect of row quantization with a temporary Linux memory file."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_layer import digest
from gguf_source import GGUF
from matrix_codec import blocks
from verify_layer import decode


def reconstruct(source, fd, names, optimize, workers):
    if not 1 <= workers <= 4 or len(set(names)) != len(names) or not names:
        raise ValueError("invalid work list")
    model = GGUF(source)
    offsets = []
    for name in names:
        x = model.matrix(name)
        if x.dtype != np.dtype("<f2"):
            raise ValueError("expected FP16")
        offsets.append((x.offset, x.offset + x.nbytes, name))
    offsets.sort()
    size = source.stat().st_size
    if os.fstat(fd).st_size:
        raise ValueError("destination must be empty")
    os.ftruncate(fd, size)
    cursor = 0
    with source.open("rb") as stream:
        for start, end, _ in offsets + [(size, size, None)]:
            if not cursor <= start <= end <= size:
                raise ValueError("overlapping or truncated matrix")
            stream.seek(cursor)
            while cursor < start:
                chunk = stream.read(min(4 << 20, start - cursor))
                if not chunk or os.pwrite(fd, chunk, cursor) != len(chunk):
                    raise OSError("short transfer")
                cursor += len(chunk)
            cursor = end

    def convert(item):
        offset, end, name = item
        x = model.matrix(name)
        written = 0
        for _, words, step in blocks(x, 4, optimize=optimize):
            y = (decode(words, 4) * step).astype("<f2")
            if not np.isfinite(y).all() or os.pwrite(fd, y, offset + written) != y.nbytes:
                raise ValueError(name)
            written += y.nbytes
        if offset + written != end:
            raise OSError(name)
        return written

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(convert, offsets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mode", choices=["direct", "fit"])
    parser.add_argument("scorer", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("windows", type=int)
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("gemma_check.json").read_bytes())
    if digest(args.source) != expected["source_sha256"]:
        raise ValueError("unrecognized Gemma source")
    model = GGUF(args.source)
    names = sorted(set(model.shapes) - {"token_embd.weight"})
    if model.architecture != "gemma3" or len(names) != 238:
        raise ValueError("unexpected projection set")
    fd = os.memfd_create("quality-probe", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    try:
        written = reconstruct(args.source, fd, names, args.mode == "fit", 3)
        if written != 2 * expected["codes"]["4"]:
            raise ValueError("projection coverage")
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        path = Path(f"/proc/self/fd/{fd}")
        print("reconstructed", written, digest(path), flush=True)
        subprocess.run([args.scorer.resolve(), path, args.corpus, str(args.windows)],
                       pass_fds=(fd,), check=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
