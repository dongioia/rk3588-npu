# SPDX-License-Identifier: MIT
"""Compare W4 weight reconstruction on a fixed, architecture-neutral sample."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import re
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_source import GGUF
from convert_layer import digest
from matrix_codec import blocks
from verify_layer import check_native, decode


def probe(path, pack):
    model = GGUF(path)
    layers = sorted({int(m[1]) for key in model.shapes
                     if (m := re.fullmatch(r"blk\.(\d+)\.ffn_down\.weight", key))})
    if len(layers) < 3:
        raise ValueError("need three distinct blocks")
    samples = []
    for layer in (layers[0], layers[len(layers) // 2], layers[-1]):
        for role in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{role}.weight"
            n, k = model.shapes[name]
            if n < 128 or k % 32:
                raise ValueError(name)
            x = model.rows(name, np.linspace(0, n - 1, 128, dtype=np.int64))
            losses = []
            row = dict(name=name, k=k, energy=float(np.sum(x.astype(np.float64) ** 2)))
            for flag in (False, True):
                _, words, step = next(blocks(x, 4, optimize=flag))
                codes = decode(words, 4)
                residual = (x - codes * step).astype(np.float64)
                losses.append(np.sum(residual ** 2, axis=1))
                if flag:
                    row["native_sha256"] = check_native(codes, pack)
            if np.any(losses[1] > losses[0]):
                raise ValueError("regression in " + name)
            row.update(baseline=float(losses[0].sum()), fitted=float(losses[1].sum()),
                       improved_rows=int(np.sum(losses[1] < losses[0])))
            samples.append(row)
    return dict(architecture=model.architecture, source_sha256=digest(path), samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    pack = ct.CDLL(str(args.library.resolve())).check_pack
    pack.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    pack.restype = ct.c_int
    print(json.dumps([probe(p, pack) for p in args.models], indent=2, allow_nan=False))
