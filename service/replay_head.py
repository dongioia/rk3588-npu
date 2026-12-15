# SPDX-License-Identifier: MIT
"""Replay the Qwen3.5 W8 output projection on CPU from an isolated G1 trace."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np


def tensor(path, key, storage, shape, dtype):
    with path.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        if not 0 < size < 16_000_000:
            raise ValueError('invalid tensor header')
        meta = json.loads(f.read(size))[key]
    start, end = meta['data_offsets']
    if (meta['dtype'] != storage or meta['shape'] != list(shape) or
            not 0 <= start < end <= path.stat().st_size - size - 8 or
            end - start != np.prod(shape) * np.dtype(dtype).itemsize):
        raise ValueError(key)
    return np.memmap(path, dtype=dtype, offset=8 + size + start, mode='r', shape=shape)


def project(x, norm, packed, scales):
    x = x.astype(np.float64)
    x *= (1.0 + norm) / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-6)
    # Compare against a floating activation and a symmetric A8 approximation.
    step = np.max(np.abs(x), axis=1, keepdims=True) / 127
    if not np.all(np.isfinite(step) & (step > 0)):
        raise ValueError('invalid activation')
    q = np.rint(x / step).clip(-127, 127) * step
    vectors = np.concatenate((x, q))
    result = np.empty((len(vectors), len(scales)), dtype=np.float64)
    for start in range(0, len(scales), 2048):
        chunk = slice(start, start + 2048)
        weights = packed[chunk].view(np.uint8).astype(np.float64) - 128
        result[:, chunk] = (vectors @ weights.T) * scales[chunk].reshape(1, -1)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite output')
    return np.split(result, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    head = args.model / 'model-00004.safetensors'
    norm_file = args.model / 'model-00006.safetensors'
    packed = tensor(head, 'lm_head.weight_packed', 'I32', (248320, 640), '<i4')
    scale = tensor(head, 'lm_head.weight_scale', 'F32', (248320, 1), '<f4')
    norm = tensor(norm_file, 'model.language_model.norm.weight', 'BF16', (2560,), '<u2')
    norm = (norm.astype('<u4') << 16).view('<f4').astype(np.float64)
    positions = [24, 25, 26, 30, 31, 32]
    records = np.fromfile(args.trace / 'hidden.f32le',
                          dtype=[('end','<u4'),('layer','<u4'),('x','<f4',2560)])
    if list(zip(records['end'], records['layer'])) != [
            (511 + p, layer) for p in positions for layer in range(33)]:
        raise ValueError('trace order')
    observed = np.memmap(args.trace / 'logits.f32le', dtype='<f4', mode='r',
                         shape=(129, 248320))[np.array(positions)-1].astype(np.float64)
    floating, quant = project(records['x'][32::33], norm, packed, scale)
    for i, pos in enumerate(positions):
        result = dict(position=pos, server=int(observed[i].argmax()))
        for name, row in [('w8_float', floating[i]), ('w8_a8', quant[i])]:
            order = np.argsort(-row)[:2]
            err = row - observed[i]
            result[name] = dict(top=int(order[0]), margin=float(row[order[0]]-row[order[1]]),
                                max_abs=float(np.abs(err).max()), rmse=float(np.sqrt(np.mean(err*err))))
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
