# SPDX-License-Identifier: MIT
"""Step 1: express the original Qwen3.5-4B weights in the basis of the NPU checkpoint.

The NPU checkpoint folds the normalization gains into the matrices that follow each norm and rotates the
residual stream with a signed Hadamard matrix R. R is recovered from the two embedding tables
(E_rot = E R). The original weights are read from the Q8_0 GGUF. Result: WORK/orig-rot.safetensors (F16).

usage: rotate.py --base BASE_CHECKPOINT --original Qwen3.5-4B-Q8_0.gguf --work WORK
"""
import argparse
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

from checkpoint import npu_tensors
from emulator import DEVICE, log


def gguf_reader(path):
    """(tensor table, function returning one tensor dequantized to FP32 in Hugging Face layout)."""
    reader = gguf.GGUFReader(str(path))
    tensors = {x.name: x for x in reader.tensors}

    def get(name):
        x = tensors[name]
        values = gguf.quants.dequantize(x.data, x.tensor_type)
        shape = [int(d) for d in reversed(x.shape)]
        return torch.from_numpy(np.ascontiguousarray(values).astype(np.float32)).view(*shape)

    return tensors, get


def untile(x, dim, head_dim, k=16, r=2):
    """The GGUF keeps the value heads tiled [K0, K1, .., K0, K1, ..]; Hugging Face groups them by K head."""
    shape = list(x.shape)
    y = x.reshape(*shape[:dim], r, k, head_dim, *shape[dim + 1:])
    return y.transpose(dim, dim + 1).reshape(*shape)


def rotation(embedding, rotated):
    """Solve rotated = embedding R, then snap R to +-1/sqrt(n). Returns R and the two residuals."""
    n = embedding.shape[1]
    a, b = embedding[:20000].double().to(DEVICE), rotated[:20000].double().to(DEVICE)
    solution = torch.linalg.lstsq(a, b).solution
    snapped = torch.sign(solution) / n ** .5
    snap_error = float((solution - snapped).abs().max() * n ** .5)
    orthogonality_error = float((snapped @ snapped.T - torch.eye(n, device=DEVICE)).abs().max())
    return snapped.float(), snap_error, orthogonality_error


def rotated_originals(rotated_embedding, path):
    """Hugging Face name -> original Linear weight in the rotated basis, norm gains folded in."""
    tensors, get = gguf_reader(path)
    layers = "model.language_model.layers."
    embedding = get("token_embd.weight")
    r, snap_error, orthogonality_error = rotation(embedding, rotated_embedding)
    log(f"rotation recovered: distance from +-1/sqrt(n) {snap_error:.2e}, "
        f"orthogonality {orthogonality_error:.2e}")

    def reads_residual(weight, gain):  # the matrix reads the normalized residual
        return ((weight.to(DEVICE) * gain.to(DEVICE)) @ r).cpu()

    def writes_residual(weight):
        return (r.T @ weight.to(DEVICE)).cpu()

    result = {}
    for i in range(32):
        block, name = f"blk.{i}.", f"{layers}{i}."
        attention_gain, mlp_gain = get(block + "attn_norm.weight"), get(block + "post_attention_norm.weight")
        weights = {}
        if block + "ssm_out.weight" in tensors:
            qkv = get(block + "attn_qkv.weight")
            qkv = torch.cat((qkv[:4096], untile(qkv[4096:], 0, 128)))
            weights["linear_attn.in_proj_qkv"] = qkv
            weights["linear_attn.in_proj_z"] = untile(get(block + "attn_gate.weight"), 0, 128)
            weights["linear_attn.in_proj_a"] = untile(get(block + "ssm_alpha.weight"), 0, 1)
            weights["linear_attn.in_proj_b"] = untile(get(block + "ssm_beta.weight"), 0, 1)
            weights["linear_attn.out_proj"] = untile(get(block + "ssm_out.weight"), 1, 128)
        else:
            for x in "qkv":
                weights[f"self_attn.{x}_proj"] = get(block + f"attn_{x}.weight")
            weights["self_attn.o_proj"] = get(block + "attn_output.weight")
        for x in ("gate", "up", "down"):
            weights[f"mlp.{x}_proj"] = get(block + f"ffn_{x}.weight")
        for short, weight in weights.items():
            if short.endswith(("out_proj", "o_proj", "down_proj")):
                result[name + short] = writes_residual(weight)
            else:
                gain = mlp_gain if short.startswith("mlp") else attention_gain
                result[name + short] = reads_residual(weight, gain)
    result["lm_head"] = reads_residual(embedding, get("output_norm.weight"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True)
    plain, _ = npu_tensors(args.base)
    originals = rotated_originals(plain["model.language_model.embed_tokens.weight"].float(), args.original)
    save_file({k: v.half().contiguous() for k, v in originals.items()}, args.work / "orig-rot.safetensors")
    log("written", args.work / "orig-rot.safetensors", len(originals), "tensors")


if __name__ == "__main__":
    main()
