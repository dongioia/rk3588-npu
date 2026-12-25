# SPDX-License-Identifier: MIT
"""Step 5: write a new 4-bit set in the engine's checkpoint format.

Only the shards that hold 4-bit matrices are rewritten; every other file of the base checkpoint is hard
linked into the output directory, which must be new or empty and must not be the base. The result is read
back and compared with the input tensors.

usage: export.py --base BASE_CHECKPOINT --weights WORK/v4t.safetensors --out MODEL
"""
import argparse
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from checkpoint import npu_tensors, pack4, w4_targets


def export(base, weights, out):
    """Returns the names of the rewritten shards."""
    if out.exists() and out.samefile(base):
        raise ValueError(f"the output directory is the base checkpoint: {out}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"the output directory is not empty: {out}")
    new = load_file(weights)
    w4 = w4_targets(base)
    assert {key[:-2] for key in new} == set(w4)
    out.mkdir(exist_ok=True)
    changed = []
    for source in sorted(base.iterdir()):
        if source.is_dir():
            continue
        target = out / source.name
        if source.suffix == ".safetensors":
            with safe_open(source, "pt") as shard:
                metadata = shard.metadata()
                keys = set(shard.keys())
            if any(name + ".weight_packed" in keys for name in w4):
                tensors = load_file(source)
                for name in w4:
                    key = name + ".weight_packed"
                    if key in tensors:
                        packed = pack4(new[name + ".q"])
                        tensors[key] = packed.view(tensors[key].dtype).view(tensors[key].shape).clone()
                    key = name + ".weight_scale"
                    if key in tensors:
                        tensors[key] = new[name + ".s"].to(tensors[key].dtype).view(tensors[key].shape).clone()
                save_file(tensors, target, metadata=metadata)
                changed.append(source.name)
                sizes = target.stat().st_size, source.stat().st_size
                assert sizes[0] == sizes[1], sizes
                continue
        try:
            os.link(source.resolve(), target)  # a Hugging Face cache snapshot holds symlinks
        except OSError:  # another file system
            shutil.copy2(source, target)
    return changed


def verify(base, weights, out):
    """4-bit matrices must equal the new set, 8-bit matrices must equal the base. Returns their counts."""
    new = load_file(weights)
    written, original = npu_tensors(out)[1], npu_tensors(base)[1]
    for name, (codes, scale, bits) in written.items():
        if bits == 4:
            assert torch.equal(codes, new[name + ".q"]) and torch.equal(scale, new[name + ".s"].float()), name
        else:
            assert torch.equal(codes, original[name][0]) and torch.equal(scale, original[name][1]), name
    counts = [bits for _, _, bits in written.values()]
    return counts.count(4), counts.count(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    changed = export(args.base, args.weights, args.out)
    four, eight = verify(args.base, args.weights, args.out)
    size = round(sum((args.out / name).stat().st_size for name in changed) / 1e9, 2)
    print(f"verified: {four} new 4-bit matrices, {eight} unchanged 8-bit; changed shards {changed} {size} GB")


if __name__ == "__main__":
    main()
