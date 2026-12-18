# SPDX-License-Identifier: MIT
"""Independently recompute the rounding decisions with NumPy."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from safetensors import safe_open

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_layer import PLAN, PREFIX, SHARD, digest
from verify_layer import decode


def check(source, output):
    if digest(source) != SHARD:
        raise ValueError("unexpected source")
    copied, checked = 0, 0
    with safe_open(str(source), framework="pt") as src, safe_open(str(output), framework="pt") as dst:
        expected = set()
        for key in src.keys():
            if not key.startswith(PREFIX):
                continue
            tensor = src.get_tensor(key)
            module = key[len(PREFIX):].removesuffix(".weight")
            if module not in PLAN:
                other = dst.get_tensor(key)
                if tensor.dtype != other.dtype or tensor.shape != other.shape or not tensor.equal(other):
                    raise ValueError(key)
                copied += 1
                expected.add(key)
                continue
            bits, n, k = PLAN[module]
            scale = dst.get_tensor(key + "_scale").numpy()
            codes = decode(dst.get_tensor(key + "_packed").numpy(), bits)
            limit = (1 << (bits - 1)) - 1
            if dst.get_tensor(key + "_shape").tolist() != [n, k] or scale.shape != (n, 1):
                raise ValueError(key)
            for i in range(0, n, 128):
                values = tensor[i:i + 128].float().numpy()
                peak = np.max(np.abs(values), axis=1, keepdims=True)
                step = np.where(peak == 0, np.float32(1), peak / np.float32(limit))
                if not np.array_equal(scale[i:i + 128], step):
                    raise ValueError("scale mismatch " + key)
                if not np.array_equal(codes[i:i + 128], np.rint(values / step)):
                    raise ValueError("rounding mismatch " + key)
            expected.update(key + suffix for suffix in ("_scale", "_shape", "_packed"))
            checked += n * k
        if expected != set(dst.keys()) or copied != 6 or checked != sum(n*k for _, n, k in PLAN.values()):
            raise ValueError("unexpected layer coverage")
    return dict(codes=checked, unchanged=copied, tensors=len(expected), numpy=np.__version__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("layer", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.source, args.layer)))
