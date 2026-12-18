# SPDX-License-Identifier: MIT
"""Build a text-only weight set. Never replace a live model directory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_layer import SHARD, digest
from matrix_codec import blocks

FIRST = "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"
BASE = "model.language_model."


def precision(name):
    if name == "lm_head" or name.endswith((".in_proj_a", ".in_proj_b")):
        return 8
    if name.endswith(".mlp.down_proj") and int(name.split(".")[3]) in (1, 14, 28):
        return 8
    return 4


def compress(tensor, bits):
    n, k = tensor.shape
    packed = np.empty((n, k // (32 // bits)), dtype="<i4")
    scales = np.empty((n, 1), dtype="<f4")
    for start in range(0, n, 128):
        part = tensor[start:start + 128].float()
        _, words, step = next(blocks(part.numpy(), bits))
        # Verify the codec independently using integer shifts and PyTorch.
        scale = part.abs().amax(dim=1, keepdim=True) / ((1 << (bits - 1)) - 1)
        scale[scale == 0] = 1
        expected = (part / scale).round().int()
        decoded = torch.from_numpy(words)
        if not torch.equal(scale, torch.from_numpy(step)):
            raise ValueError("scale mismatch")
        for j in range(32 // bits):
            q = ((decoded >> (j * bits)) & ((1 << bits) - 1)) - (1 << (bits - 1))
            if not torch.equal(q, expected[:, j::32 // bits]):
                raise ValueError("packed code mismatch")
        packed[start:start + len(words)] = words
        scales[start:start + len(words)] = step
    return {"_packed": torch.from_numpy(packed), "_scale": torch.from_numpy(scales),
            "_shape": torch.tensor([n, k], dtype=torch.int64)}


def run(folder, dest, config):
    if hashlib.sha1(b"blob 3161\0" + config.read_bytes()).hexdigest() != "557d961b205319c6a7da5f757f565b69b3967b7d":
        raise ValueError("unexpected configuration")
    cfg = json.loads(config.read_bytes())
    sources = {}
    for i, sha in enumerate((FIRST, SHARD), 1):
        path = folder / f"model.safetensors-{i:05d}-of-00002.safetensors"
        if digest(path) != sha:
            raise ValueError("source hash")
        with safe_open(str(path), framework="pt") as src:
            for name in src.keys():
                if name.startswith(BASE):
                    if name in sources:
                        raise ValueError("duplicate key")
                    sources[name] = path
    if len(sources) != 426 or not cfg["tie_word_embeddings"]:
        raise ValueError("unexpected text checkpoint")
    dest.mkdir()
    targets = {4: [], 8: []}
    index, hashes = {}, {}
    total = 0
    for i in range(34):
        if i < 32:
            names = sorted(k for k in sources if k.startswith(f"{BASE}layers.{i}."))
        elif i == 32:
            names = [BASE + "embed_tokens.weight", BASE + "norm.weight"]
        else:
            names = ["lm_head.weight"]
        tensors = {}
        for name in names:
            key = BASE + "embed_tokens.weight" if name == "lm_head.weight" else name
            with safe_open(str(sources[key]), framework="pt") as src:
                x = src.get_tensor(key)
                if x.ndim != 2 or i == 32:
                    tensors[name] = x
                    continue
                module = name.removesuffix(".weight")
                bits = precision(module)
                targets[bits].append(module)
                total += x.numel()
                for suffix, value in compress(x, bits).items():
                    tensors[name + suffix] = value
        file = dest / f"model-{i+1:05d}.safetensors"
        save_file(tensors, str(file))
        with safe_open(str(file), framework="pt") as saved:
            if set(saved.keys()) != set(tensors):
                raise ValueError("missing output")
            for name, value in tensors.items():
                if not torch.equal(value, saved.get_tensor(name)):
                    raise ValueError(name)
                index[name] = file.name
        hashes[file.name] = digest(file)
        print(i, len(index), flush=True)
    counts = {str(b): len(v) for b, v in targets.items()}
    if counts != {"4": 197, "8": 52}:
        raise ValueError(counts)
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    groups = {}
    for b in targets:
        groups[f"w{b}"] = dict(format="pack-quantized", targets=targets[b],
            weights=dict(num_bits=b, type="int", strategy="channel", symmetric=True, dynamic=False),
            input_activations=dict(num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True))
    cfg["quantization_config"] = dict(config_groups=groups, format="pack-quantized",
                                       quant_method="compressed-tensors", quantization_status="compressed")
    for name, data in [("model.safetensors.index.json", dict(weight_map=index)), ("config.json", cfg)]:
        (dest / name).write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        hashes[name] = digest(dest / name)
    report = dict(counts=counts, tensors=len(index), codes=total, files=hashes,
                  bytes=sum((dest / k).stat().st_size for k in hashes))
    (dest / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "dest", "config"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.folder, a.dest, a.config)
