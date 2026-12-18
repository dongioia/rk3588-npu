# SPDX-License-Identifier: MIT
"""Bounded-memory, model-independent symmetric per-row compression."""
import numpy as np


def blocks(matrix, bits, rows=128):
    if bits not in (4, 8) or matrix.ndim != 2 or rows <= 0 or matrix.dtype.kind != "f":
        raise ValueError("expected W4 or W8 and a real matrix")
    n, k = matrix.shape
    if not n or not k or k % (32 // bits):
        raise ValueError("expected complete 32-bit words")
    bias = 1 << (bits - 1)
    for i in range(0, n, rows):
        x = matrix[i:i + rows].astype(np.float32, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite weight")
        scale = np.abs(x).max(axis=1, keepdims=True) / np.float32(bias - 1)
        if np.any((scale == 0) & (x != 0)):
            raise ValueError("scale underflow")
        scale[scale == 0] = 1
        q = np.rint(x / scale).astype(np.int8)
        raw = (q.astype(np.int16) + bias).astype(np.uint8)
        if bits == 4:
            raw = raw[:, ::2] | (raw[:, 1::2] << 4)
        yield i, np.ascontiguousarray(raw).view("<i4"), scale.astype("<f4", copy=False)
