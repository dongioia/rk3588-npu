# SPDX-License-Identifier: MIT
"""Bounded-memory, model-independent symmetric per-row compression."""
import numpy as np


def fit_w4(values, initial):
    """Optional offline scale search inspired by Jiaxing Hu's Charsiu.

    See CHARSIU.md for attribution and differences. This criterion assigns
    equal weight to all coefficients and requires no activation corpus.
    """
    best = initial.copy()
    error = np.full(len(values), np.inf)
    for factor in (1., .9375, .875, .8125, .75, .6875, .625, .5625, .5):
        candidate = initial * np.float32(factor)
        candidate = np.where(candidate > 0, candidate, initial)
        q = np.clip(np.rint(values / candidate), -7, 7)
        loss = np.sum((values - candidate * q).astype(np.float64) ** 2, axis=1)
        improve = loss < error
        best[improve] = candidate[improve]
        error[improve] = loss[improve]
    return best


def blocks(matrix, bits, rows=128, *, optimize=False):
    if optimize and bits != 4:
        raise ValueError("scale search only supports W4")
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
        if optimize:
            scale = fit_w4(x, scale)
        q = np.clip(np.rint(x / scale), 1 - bias, bias - 1).astype(np.int8)
        raw = (q.astype(np.int16) + bias).astype(np.uint8)
        if bits == 4:
            raw = raw[:, ::2] | (raw[:, 1::2] << 4)
        yield i, np.ascontiguousarray(raw).view("<i4"), scale.astype("<f4", copy=False)
