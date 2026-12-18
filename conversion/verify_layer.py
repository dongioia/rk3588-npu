# SPDX-License-Identifier: MIT
"""Check locally produced layer files and the installed checkpoint on ARM64."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_layer import PLAN, PREFIX, SHARD, digest


def read(path, key):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 16 << 20:
            raise ValueError("invalid header size")
        item = json.loads(f.read(size))[key]
        dtype = np.dtype({"I32": "<i4", "I64": "<i8", "F32": "<f4"}[item["dtype"]])
        start, end = item["data_offsets"]
        if not 0 <= start < end <= path.stat().st_size - size - 8:
            raise ValueError(key)
        f.seek(8 + size + start)
        return np.frombuffer(f.read(end - start), dtype=dtype).reshape(item["shape"])


def decode(words, bits):
    if words.dtype != np.dtype("<i4") or words.ndim != 2 or bits not in (4, 8):
        raise ValueError("bad packed matrix")
    raw = words.view(np.uint8)
    if bits == 4:
        raw = np.stack((raw & 15, raw >> 4), axis=2).reshape(len(words), -1)
    return (raw ^ (1 << (bits - 1))).view(np.int8) if bits == 8 else raw.astype(np.int8) - 8


def check_native(codes, pack):
    n, k = codes.shape
    if n % 64 or k % 32 or codes.dtype != np.int8:
        raise ValueError("expected complete N64 K32 tiles")
    src = np.ascontiguousarray(codes.T)
    actual = np.empty(n * k // 2, np.uint8)
    if pack(k, n, src.ctypes.data, actual.ctypes.data):
        raise ValueError("native pack failed")
    pairs = ((codes[:, ::2] & 15) << 4) | (codes[:, 1::2] & 15)
    expected = pairs.view(np.uint8).reshape(n // 64, 64, k // 32, 16).transpose(0, 2, 1, 3)
    if not np.array_equal(expected, actual.reshape(expected.shape)):
        raise ValueError("native byte mismatch")
    return hashlib.sha256(actual).hexdigest()


def verify(layer, report, installed, library):
    if report["source_sha256"] != SHARD or digest(layer) != report["output_sha256"]:
        raise ValueError("unexpected layer or source")
    pack = ct.CDLL(str(library.resolve())).check_pack
    pack.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    pack.restype = ct.c_int
    index = json.loads((installed / "model.safetensors.index.json").read_bytes())["weight_map"]
    results = {}
    for name, (bits, n, k) in PLAN.items():
        key = PREFIX + name + ".weight_"
        results[name] = {}
        for label in ("direct", "installed"):
            def get(suffix):
                path = layer if label == "direct" else installed / index[key + suffix]
                return read(path, key + suffix)
            scale, shape = get("scale"), get("shape")
            if shape.tolist() != [n, k] or scale.shape != (n, 1) or scale.dtype != np.float32:
                raise ValueError(name)
            if not np.isfinite(scale).all() or not (scale > 0).all():
                raise ValueError("invalid scale")
            codes = decode(get("packed"), bits)
            if codes.shape != (n, k):
                raise ValueError("invalid code shape")
            code_hash = hashlib.sha256(codes).hexdigest()
            if label == "direct" and code_hash != report["metrics"][name]["codes_sha256"]:
                raise ValueError("code mismatch")
            row = {"codes_sha256": code_hash}
            if bits == 4:
                row["native_sha256"] = check_native(codes, pack)
            results[name][label] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("layer", "report", "installed", "library"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    print(json.dumps(verify(a.layer, json.loads(a.report.read_bytes()), a.installed, a.library), indent=2))
