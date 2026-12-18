# SPDX-License-Identifier: MIT
"""Rebuild a GGUF digest from the stored projections, without rewriting the source."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma_export import tensor_map, source_digest
from gguf_source import GGUF
from verify_layer import decode


def verify(source, directory, expected):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    for name in ("config.json", "model.safetensors"):
        if source_digest(directory / name) != manifest["files"][name]:
            raise ValueError(f"{name} digest mismatch")
    if source_digest(source) != manifest["source_sha256"]:
        raise ValueError("wrong GGUF source")
    config = json.loads((directory / "config.json").read_bytes())
    projections, vectors = tensor_map(config)
    model = GGUF(source)
    weights = directory / "model.safetensors"
    with weights.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if not 0 < size < 16 << 20:
            raise ValueError("header size")
        header = json.loads(f.read(size))

    def tensor(name, dtype, shape):
        meta = header[name]
        dt = np.dtype({"I32":"<i4", "I64":"<i8", "F32":"<f4", "F16":"<f2"}[dtype])
        start, end = meta["data_offsets"]
        if (tuple(meta["shape"]) != shape or dtype != meta["dtype"] or start < 0
                or end - start != dt.itemsize * int(np.prod(shape))):
            raise ValueError(name)
        return np.memmap(weights, mode="r", offset=8 + size + start, dtype=dt, shape=shape)

    for name, (key, shape) in vectors.items():
        if not np.array_equal(model.tensor(name), tensor(key + ".weight", "F32", shape)):
            raise ValueError(name)
    embedding = model.tensor("token_embd.weight")
    stored = tensor("model.embed_tokens.weight", "F16", embedding.shape)
    for i in range(0, len(stored), 4096):
        if not np.array_equal(embedding[i:i + 4096], stored[i:i + 4096]):
            raise ValueError("embedding mismatch")
    spans = sorted((model.tensor(name).offset, key, shape) for name, (key, shape) in projections.items())
    digest = hashlib.sha256()
    with source.open("rb") as f:
        def through(stop):
            while f.tell() < stop:
                block = f.read(min(stop - f.tell(), 8 << 20))
                if not block:
                    raise ValueError("truncated source")
                digest.update(block)
        for offset, key, (n, k) in spans:
            through(offset)
            words = tensor(key + ".weight_packed", "I32", (n, k // 8))
            scale = tensor(key + ".weight_scale", "F32", (n, 1))
            if tensor(key + ".weight_shape", "I64", (2,)).tolist() != [n, k]:
                raise ValueError(key)
            for i in range(0, n, 128):
                values = decode(words[i:i+128], 4) * scale[i:i+128]
                digest.update(values.astype("<f2"))
            f.seek(offset + n * k * 2)
        through(source.stat().st_size)
    if digest.hexdigest() != expected:
        raise ValueError("reconstruction mismatch")
    return digest.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("expected")
    args = p.parse_args()
    print(verify(args.source, args.directory, args.expected))
