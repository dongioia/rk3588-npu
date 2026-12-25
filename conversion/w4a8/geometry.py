# SPDX-License-Identifier: MIT
"""Tile geometry of the engine: the largest K tile each fused group of 4-bit matrices can use.

The engine accumulates one K tile in 16 bits. With activations in [-128, 127], the worst case of a row
is 7 P + 8 N (positive side) or 8 P + 7 N (negative side), where P and N are the sums of the positive
codes and of the magnitudes of the negative codes inside the tile. K tiles are multiples of 32 up to 2048.

usage: geometry.py MODEL_A MODEL_B   (exit status 1 if the two checkpoints differ in geometry)
"""
import argparse
import sys

import torch

from checkpoint import ShardedCheckpoint


def safe_tile_mask(codes):
    """Bit t-1 is set if a K tile of 32 t columns cannot overflow in any row. codes: int8 (N, K) on CPU."""
    rows, columns = codes.shape
    blocks = -(-columns // 32)
    codes = torch.nn.functional.pad(codes, (0, blocks * 32 - columns)).to(torch.int32).view(rows, blocks, 32)
    zero = torch.zeros(rows, 1, dtype=torch.int64)
    positive, negative = codes.clamp_min(0).sum(-1), (-codes).clamp_min(0).sum(-1)
    high = torch.cat([zero, (7 * positive + 8 * negative).cumsum(1)], 1)
    low = torch.cat([zero, (8 * positive + 7 * negative).cumsum(1)], 1)
    mask = 0
    for t in range(1, min(64, blocks) + 1):
        start = torch.arange(0, blocks, t)
        end = (start + t).clamp_max(blocks)
        worst_high = int((high[:, end] - high[:, start]).max())
        worst_low = int((low[:, end] - low[:, start]).max())
        if worst_high <= 32767 and worst_low <= 32768:
            mask |= 1 << (t - 1)
    return mask


def overflowing_rows(codes, k_tile):
    """Boolean per row: True if some tile of k_tile columns can exceed the 16-bit accumulator."""
    rows, columns = codes.shape
    blocks = -(-columns // 32)
    codes = torch.nn.functional.pad(codes, (0, blocks * 32 - columns)).view(rows, blocks, 32)
    positive, negative = codes.clamp_min(0).sum(-1), (-codes).clamp_min(0).sum(-1)
    bad = torch.zeros(rows, dtype=torch.bool, device=codes.device)
    for start in range(0, blocks, k_tile // 32):
        p = positive[:, start:start + k_tile // 32].sum(1)
        n = negative[:, start:start + k_tile // 32].sum(1)
        bad |= (7 * p + 8 * n > 32767) | (8 * p + 7 * n > 32768)
    return bad


def first_tile_excess(codes, k_tile):
    """Worst sum of the first tile of each row, relative to the 16-bit limit (> 0 means overflow)."""
    tile = codes[:, :k_tile]
    positive, negative = tile.clamp_min(0).sum(1), (-tile).clamp_min(0).sum(1)
    return torch.maximum(7 * positive + 8 * negative - 32767, 8 * positive + 7 * negative - 32768)


def fused_groups(w4):
    """Matrices the engine runs as one job, restricted to the 4-bit ones."""
    for i in range(32):
        prefix = f"model.language_model.layers.{i}."
        linear = prefix + "linear_attn.in_proj_qkv" in w4
        for group in (
            [prefix + "linear_attn.in_proj_qkv", prefix + "linear_attn.in_proj_z"] if linear
            else [prefix + f"self_attn.{x}_proj" for x in "qkv"],
            [prefix + ("linear_attn.out_proj" if linear else "self_attn.o_proj")],
            [prefix + "mlp.gate_proj", prefix + "mlp.up_proj"],
            [prefix + "mlp.down_proj"],
        ):
            group = [name for name in group if name in w4]
            if group:
                yield group


def geometry(model):
    """[(matrix names, largest safe K tile, (K, N))] for every fused group of a checkpoint."""
    checkpoint = ShardedCheckpoint(model)
    result = []
    for group in fused_groups(checkpoint.w4):
        mask, n, k = (1 << 64) - 1, 0, 0
        for name in group:
            codes = checkpoint.matrix(name)[0]
            mask &= safe_tile_mask(codes)
            n += codes.shape[0]
            k = codes.shape[1]
        result.append((group, mask.bit_length() * 32, (k, n)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_a")
    parser.add_argument("model_b")
    args = parser.parse_args()
    a, b = geometry(args.model_a), geometry(args.model_b)
    bad = [(x[0][0], x[1], y[1]) for x, y in zip(a, b) if x[1:] != y[1:]]
    print("groups", len(a), len(b), "with another K tile:", len(bad), bad[:4])
    sys.exit(bool(bad) or len(a) != len(b))


if __name__ == "__main__":
    main()
