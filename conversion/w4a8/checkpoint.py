# SPDX-License-Identifier: MIT
"""The NPU engine's checkpoint format: packed codes, one scale per output row, sharded safetensors."""
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open


def w4_targets(model):
    """Names of the Linear layers stored with 4-bit codes."""
    return json.loads((Path(model) / "bitwidth_manifest.json").read_text())["w4_targets"]


def layer_of(name):
    return int(re.search(r"layers\.(\d+)\.", name)[1])


def unpack4(words):
    """Packed tensor -> int8 codes (rows, columns). Offset by 8, low nibble first, little endian."""
    u = words.contiguous().view(torch.uint8)
    u = u.view(words.shape[0], -1)
    return torch.stack(((u & 15).to(torch.int8) - 8, (u >> 4).to(torch.int8) - 8), -1).flatten(1)


def pack4(codes):
    """Inverse of unpack4, as bytes. Codes must lie in [-7, 7] and the number of columns must be even."""
    u = (codes.to(torch.int16) + 8).to(torch.uint8)
    assert int(u.min()) >= 1 and int(u.max()) <= 15
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()


class ShardedCheckpoint:
    """Tensor lookup by name across the safetensors files of a model directory."""

    def __init__(self, model):
        model = Path(model)
        self.index = {}
        for path in model.glob("*.safetensors"):
            with safe_open(path, "pt") as shard:
                self.index.update({key: path for key in shard.keys()})
        self.w4 = set(w4_targets(model))

    def get(self, key):
        with safe_open(self.index[key], "pt") as shard:
            return shard.get_tensor(key)

    def matrix(self, name):
        """4-bit codes and row scales of one Linear layer."""
        return unpack4(self.get(name + ".weight_packed")), self.get(name + ".weight_scale").float().flatten()


def npu_tensors(model):
    """The text model of a checkpoint: (plain tensors, {Linear name: (int8 codes, row scales, bits)})."""
    model = Path(model)
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    w4 = set(w4_targets(model))
    raw = {}
    for filename in sorted(set(weight_map.values())):
        with safe_open(model / filename, "pt") as shard:
            for key in shard.keys():
                if not key.startswith(("model.visual", "mtp.")):
                    raw[key] = shard.get_tensor(key)
    plain, linear = {}, {}
    for key, value in raw.items():
        if key.endswith(".weight_packed"):
            name = key[:-len(".weight_packed")]
            rows, columns = [int(x) for x in raw[name + ".weight_shape"]]
            bits = 4 if name in w4 else 8
            if bits == 4:
                codes = unpack4(value.contiguous().view(torch.uint8).view(rows, -1))[:, :columns]
            elif value.dtype == torch.int8 and value.shape == (rows, columns):
                codes = value
            else:
                codes = value.contiguous().view(torch.uint8).view(rows, -1)[:, :columns]
                codes = (codes.to(torch.int16) - 128).to(torch.int8)
            linear[name] = (codes, raw[name + ".weight_scale"].float().view(rows, 1), bits)
        elif not key.endswith((".weight_scale", ".weight_shape")):
            plain[key] = value
    return plain, linear
