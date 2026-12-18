# SPDX-License-Identifier: MIT
"""Convert the first text block of the pinned Qwen3.5-4B BF16 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

SHARD = "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"
PREFIX = "model.language_model.layers.0."
PLAN = {
    "linear_attn.in_proj_a": (8, 32, 2560),
    "linear_attn.in_proj_b": (8, 32, 2560),
    "linear_attn.in_proj_qkv": (4, 8192, 2560),
    "linear_attn.in_proj_z": (4, 4096, 2560),
    "linear_attn.out_proj": (4, 2560, 4096),
    "mlp.gate_proj": (4, 9216, 2560),
    "mlp.up_proj": (4, 9216, 2560),
    "mlp.down_proj": (4, 2560, 9216),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quantize(weights, bits):
    import torch
    if bits not in (4, 8) or weights.ndim != 2 or not weights.is_floating_point():
        raise ValueError("expected a floating point matrix and 4 or 8 bits")
    n, k = weights.shape
    fields = 32 // bits
    if not n or not k or k % fields:
        raise ValueError("expected complete packed words")
    w = weights.float()
    if not torch.isfinite(w).all():
        raise ValueError("nonfinite weights")
    bias = 1 << (bits - 1)
    peak = w.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / (bias - 1))
    if (scale <= 0).any():
        raise ValueError("scale underflow")
    codes = (w / scale).round().clamp(1 - bias, bias - 1).to(torch.int8)
    words = torch.zeros((n, k // fields), dtype=torch.int32)
    for i in range(fields):
        words |= (codes[:, i::fields].int() + bias) << (bits * i)
    error = codes.float() * scale - w
    if (error.abs() > scale * 0.50001).any():
        raise ValueError("error exceeds half a quantization step")
    return words, scale, dict(
        codes_sha256=hashlib.sha256(codes.numpy().tobytes()).hexdigest(),
        max_abs=float(error.abs().max()), squared_error=float(error.square().sum(dtype=torch.float64)),
        squared_source=float(w.square().sum(dtype=torch.float64)))


def convert(source, dest):
    import torch
    import safetensors
    from safetensors import safe_open
    from safetensors.torch import save_file
    if dest.exists() or digest(source) != SHARD:
        raise ValueError("expected pinned shard and a fresh output")
    tensors, metrics = {}, {}
    with safe_open(str(source), framework="pt", device="cpu") as f:
        names = sorted(k for k in f.keys() if k.startswith(PREFIX))
        if len(names) != 14:
            raise ValueError("incomplete layer")
        for key in names:
            value = f.get_tensor(key)
            module = key.removeprefix(PREFIX).removesuffix(".weight")
            if module not in PLAN:
                tensors[key] = value
                continue
            bits, n, k = PLAN[module]
            if value.dtype != torch.bfloat16 or value.shape != (n, k):
                raise ValueError(key)
            words, scales, metrics[module] = quantize(value, bits)
            tensors[key + "_packed"] = words
            tensors[key + "_scale"] = scales
            tensors[key + "_shape"] = torch.tensor([n, k], dtype=torch.int64)
        if metrics.keys() != PLAN.keys():
            raise ValueError("missing projection")
        save_file(tensors, str(dest))
    return dict(source_sha256=SHARD, output_sha256=digest(dest), torch=str(torch.__version__),
                safetensors=safetensors.__version__, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.shard, args.output), indent=2, allow_nan=False))
