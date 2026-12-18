# SPDX-License-Identifier: MIT
"""Stream Gemma 3 GGUF weights through the common codec and the CPU W4 tiler."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_source import GGUF
from matrix_codec import blocks
from verify_layer import check_native, decode
from convert_layer import digest


def run(source, library):
    g = GGUF(source)
    parts = ("attn_k", "attn_output", "attn_q", "attn_v", "ffn_down", "ffn_gate", "ffn_up")
    projections = {f"blk.{i}.{part}.weight" for i in range(34) for part in parts}
    if g.architecture != "gemma3" or set(g.shapes) != projections | {"token_embd.weight"}:
        raise ValueError("expected Gemma 3 with 34 text blocks and tied embedding")
    pack = ct.CDLL(str(library.resolve())).check_pack
    pack.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    pack.restype = ct.c_int
    hashes = [hashlib.sha256() for _ in range(3)]
    counts = {4: 0, 8: 0}
    source_hash = digest(source)
    for name in sorted(g.shapes):
        matrix = g.matrix(name)
        bits = 4 if name in projections else 8
        n, k = matrix.shape
        codes = np.empty((n, k), np.int8) if bits == 4 else None
        for i, words, scale in blocks(matrix, bits):
            q = decode(words, bits)
            x = matrix[i:i + len(q)].astype(np.float32)
            if np.any(np.abs(q * scale - x) > 0.50001 * scale):
                raise ValueError(name)
            counts[bits] += q.size
            hashes[0].update(words)
            hashes[1].update(scale)
            if bits == 4:
                codes[i:i + len(q)] = q
        if bits == 4:
            hashes[2].update(bytes.fromhex(check_native(codes, pack)))
    return dict(architecture=g.architecture, source_sha256=source_hash, codes=counts,
                matrices=len(g.shapes), packed_sha256=hashes[0].hexdigest(),
                scales_sha256=hashes[1].hexdigest(), native_digest_sha256=hashes[2].hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.library), indent=2))
