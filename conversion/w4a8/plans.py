# SPDX-License-Identifier: MIT
"""Step 6: give the new weights the execution plans the engine measured for the base weights.

The engine stores one plan per shape, K tile and memory domain, keyed by a fingerprint of codes and
scales, and checks every field again on load. The new matrices have the same shapes and K tiles, so each
plan is moved to the SAME matrix in the new weights: fingerprint and safety mask are rewritten. Matrices
of equal shape and K tile can still differ in their N tiles, hence no other matching. 8-bit plans are
copied. A map {old fingerprint: new fingerprint} is written next to the new cache.

A C compiler (cc) is needed for the fingerprint.

usage: plans.py --base BASE_CHECKPOINT --model MODEL --base-cache CACHE --new-cache NEW_CACHE
"""
import argparse
import ctypes
import json
import re
import subprocess
import tempfile
from pathlib import Path

import torch

from checkpoint import ShardedCheckpoint
from geometry import fused_groups, safe_tile_mask


def load_fnv():
    """Compile fnv.c and return the function."""
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "fnv.so"
        source = Path(__file__).with_name("fnv.c")
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
        fnv = ctypes.CDLL(str(library)).fnv
    fnv.restype = ctypes.c_uint64
    fnv.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    return fnv


def group_identity(fnv, matrices):
    """(K, N, safe tile mask, fingerprint) of one fused group given as [(codes, scales)]."""
    mask = (1 << 64) - 1
    for codes, _ in matrices:
        mask &= safe_tile_mask(codes)
    k = matrices[0][0].shape[1]
    n = sum(codes.shape[0] for codes, _ in matrices)
    transposed = torch.cat([codes for codes, _ in matrices]).t().contiguous()
    scales = torch.cat([scale for _, scale in matrices]).contiguous()
    h = 1469598103934665603
    for value in (k, n):
        h = fnv(h, value.to_bytes(8, "little"), 8)
    h = fnv(h, transposed.numpy().ctypes.data, transposed.numel())
    return k, n, mask, fnv(h, scales.numpy().ctypes.data, scales.numel() * 4)


def read_plans(cache):
    """{(K, N, K tile, fingerprint): {M: file text}} of the 4-bit plan files."""
    plans = {}
    for path in cache.glob("w4-*.tune"):
        match = re.match(r"w4-m(\d+)-k(\d+)-n(\d+)-kt(\d+)-fp([0-9a-f]{16})", path.name)
        m, k, n, k_tile, h = match.groups()
        plans.setdefault((int(k), int(n), int(k_tile), int(h, 16)), {})[int(m)] = path.read_text()
    return plans


def move_plan(text, k_tile, old, new, mask):
    """Rewrite fingerprint and safety mask of one plan file, checking the fields it relies on."""
    lines = text.split("\n")
    key = lines[1].split(" ")
    assert len(key) == 22 and (int(key[15]), int(key[16]), int(key[18])) == (k_tile, *old), lines[1]
    key[16], key[18] = str(new), str(mask)
    lines[1] = " ".join(key)
    for j in (2, 3):  # the "fastest" and "stable" lines
        fields = lines[j].split(" ")
        assert int(fields[5]) == int(fields[15]) == int(fields[16]) == k_tile, lines[j]
        assert int(fields[19]) == old[0], lines[j]
        fields[19] = str(new)
        lines[j] = " ".join(fields)
    return "\n".join(lines)


def inherit(base, model, base_cache, new_cache):
    """Returns (K tiles of the 4-bit groups, number of groups with a plan, number of plan files moved)."""
    fnv = load_fnv()
    new_cache.mkdir(exist_ok=True)
    assert not any(new_cache.iterdir()), "the new cache must start empty"
    new_model, base_model = ShardedCheckpoint(model), ShardedCheckpoint(base)
    assert new_model.w4 == base_model.w4
    plans = read_plans(base_cache)
    used, written, tiles, table = set(), 0, 0, {}
    for group in fused_groups(new_model.w4):
        k, n, mask, h = group_identity(fnv, [new_model.matrix(name) for name in group])
        k0, n0, mask0, h0 = group_identity(fnv, [base_model.matrix(name) for name in group])
        k_tile = mask.bit_length() * 32
        tiles += -(-k // k_tile)
        assert (k, n, k_tile) == (k0, n0, mask0.bit_length() * 32), (group[0], k_tile, mask0.bit_length() * 32)
        own = plans.get((k, n, k_tile, h0))  # the cache holds one representative matrix per geometry
        if not own:
            continue
        used.add((k, n, k_tile, h0))
        for m, text in own.items():
            name = f"w4-m{m}-k{k}-n{n}-kt{k_tile}-fp{h:016x}.tune"
            (new_cache / name).write_text(move_plan(text, k_tile, (h0, mask0), h, mask))
            written += 1
        table[f"{h0:016x}"] = f"{h:016x}"
    for path in base_cache.glob("w8-*.tune"):
        (new_cache / path.name).write_bytes(path.read_bytes())
    (new_cache.parent / (new_cache.name + "-map.json")).write_text(json.dumps(table))
    assert len(used) == len(plans) and written == sum(map(len, plans.values())), "a base plan has no matrix"
    return tiles, len(table), written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="exported checkpoint")
    parser.add_argument("--base-cache", required=True, type=Path)
    parser.add_argument("--new-cache", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tiles, groups, written = inherit(args.base, args.model, args.base_cache, args.new_cache)
    print("K tiles", tiles, "groups with a plan", groups, "4-bit plan files", written)


if __name__ == "__main__":
    main()
