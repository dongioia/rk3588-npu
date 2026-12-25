# SPDX-License-Identifier: MIT
"""Step 3 (stage 1): new 4-bit codes and scales by GPTQ, keeping the engine's compiled K tiles.

Symmetric per-row GPTQ (damping 0.01, block 128) on the Hessians of the calibration answers. Then, for
every matrix, the largest safe K tile is made exactly equal to the one of the base checkpoint:
rows that would overflow get a larger scale, and if no row fills the tile, one row is filled up to the
16-bit limit so that a tile 32 columns larger is not safe. Result: WORK/v4.safetensors.

usage: calibrate.py --base BASE_CHECKPOINT --work WORK
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from checkpoint import layer_of
from emulator import DEVICE, Emulator, load_originals, log
from geometry import first_tile_excess, geometry, overflowing_rows

# Which Hessian a matrix uses: matrices that read the same vector share one.
HESSIAN_OF = {"in_proj_qkv": "in", "in_proj_z": "in", "q_proj": "in", "k_proj": "in", "v_proj": "in",
              "out_proj": "out", "o_proj": "out", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "down"}
# One matrix per shared input is enough to collect its Hessian.
TAPPED = {"in_proj_qkv", "q_proj", "out_proj", "o_proj", "gate_proj", "down_proj"}


def compiled_k_tiles(base):
    """K tile the engine certifies for each fused group of the base weights. The engine has this geometry
    compiled in, so new weights must keep it."""
    return {name: k_tile for group, k_tile, _ in geometry(base) for name in group}


def hessians(emulator, sequences, layers):
    """{(layer, key): X^T X over all tokens of the inputs read by the matrices of those layers}."""
    totals, hooks, current = {}, [], {}

    def tap(key):
        def hook(module, inputs):
            x = inputs[0][current["mask"]].float()
            total = totals.get(key)
            if total is None:
                total = totals[key] = torch.zeros(x.shape[1], x.shape[1], device=DEVICE)
            total.addmm_(x.T, x)
        return hook

    for name, module in emulator.linears.items():
        short = name.split(".")[-1]
        if short in TAPPED and layer_of(name) in layers:
            hooks.append(module.register_forward_pre_hook(tap((layer_of(name), HESSIAN_OF[short]))))
    sequences = sorted(sequences, key=len)
    for start in range(0, len(sequences), 16):
        group = sequences[start:start + 16]
        n = max(map(len, group))
        current["mask"] = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in group], device=DEVICE).bool()
        ids = torch.tensor([s + [0] * (n - len(s)) for s in group], device=DEVICE)
        emulator.model.model(input_ids=ids, use_cache=False)
    for hook in hooks:
        hook.remove()
    return {key: value.cpu() for key, value in totals.items()}


def quantize(weight, hessian, k_tile, block=128, damp=.01):
    """GPTQ of one matrix with largest safe K tile exactly k_tile.

    Returns ((int8 codes, row scales), number of rows rescaled, True if the tile limit is exact).
    """
    x, hessian = weight.to(DEVICE).float().clone(), hessian.to(DEVICE).double()
    importance = hessian.diagonal().clone()
    hessian.diagonal().add_(damp * importance.mean())
    order = torch.argsort(importance, descending=True)
    x, hessian, importance = x[:, order], hessian[order][:, order], importance[order].float()
    top = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
    inverse = torch.argsort(order)

    # Row scale: the one of 27 fractions of max/7 with the smallest importance-weighted rounding error.
    best, scale = None, None
    for factor in torch.linspace(.35, 1, 27).tolist():
        candidate = top * factor
        error = (torch.round(x / candidate).clamp(-7, 7) * candidate - x) ** 2
        error = (error * importance).sum(1, keepdim=True)
        if best is None:
            best, scale = error, candidate
        else:
            scale = torch.where(error < best, candidate, scale)
            best = torch.minimum(best, error)
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True).float()
    del hessian
    k = x.shape[1]

    def gptq_rows(target, scales):
        """Codes (columns in importance order) of the given rows with the given scales."""
        target = target.clone()
        codes = torch.empty_like(target)
        for a in range(0, k, block):
            b = min(a + block, k)
            panel, diagonal = target[:, a:b], upper[a:b, a:b]
            errors = torch.empty(target.shape[0], b - a, device=DEVICE)
            for j in range(b - a):
                q = torch.round(panel[:, j:j + 1] / scales).clamp_(-7, 7)
                codes[:, a + j] = q[:, 0]
                error = (panel[:, j:j + 1] - q * scales) / diagonal[j, j]
                errors[:, j] = error[:, 0]
                panel[:, j:] -= error * diagonal[j:j + 1, j:]
            if b < k:
                target[:, b:] -= errors @ upper[a:b, b:]
        return codes

    codes = gptq_rows(x, scale)

    # Overflowing rows: the smallest of eight larger scales that fits.
    scale, bad, rescaled, rounds = scale.clone(), overflowing_rows(codes[:, inverse], k_tile), None, 0
    larger = 1.02 ** torch.arange(1, 9, device=DEVICE)
    while bad.any():
        rescaled = rescaled or int(bad.sum())
        rounds += 1
        assert rounds < 12
        for i in bad.nonzero()[:, 0].split(1200):
            candidates = (scale[i] * larger).reshape(-1, 1)
            q = gptq_rows(x[i].repeat_interleave(8, 0), candidates)
            fits = ~overflowing_rows(q[:, inverse], k_tile).view(len(i), 8)
            chosen = torch.where(fits.any(1), fits.int().argmax(1), 7) + torch.arange(len(i), device=DEVICE) * 8
            scale[i], codes[i] = candidates[chosen], q[chosen]
        bad = overflowing_rows(codes[:, inverse], k_tile)

    # No row may fill the tile yet: then a tile 32 columns larger would also be safe.
    tight = (k_tile >= min(2048, -(-k // 32) * 32)
             or bool((first_tile_excess(codes[:, inverse], k_tile + 32) > 0).any()))
    if not tight:  # try rows whose first tile is the fullest compared with their other tiles
        current = codes[:, inverse]
        others = [first_tile_excess(current[:, a:], k_tile) for a in range(k_tile, k, k_tile)]
        lead = first_tile_excess(current, k_tile).float() - torch.stack(others).amax(0).float()
        near = first_tile_excess(current, k_tile + 32).float()
        for score in (near, lead, near + lead):
            for part in score.topk(24).indices.split(6):
                candidates = (scale[part] * .998 ** torch.arange(1, 257, device=DEVICE)).reshape(-1, 1)
                q = gptq_rows(x[part].repeat_interleave(256, 0), candidates)
                c = q[:, inverse]
                fits = ~overflowing_rows(c, k_tile) & (first_tile_excess(c, k_tile + 32) > 0)
                fits = fits.nonzero()[:, 0]
                if len(fits):
                    chosen = fits[(fits % 256).argmin()]
                    row = part[chosen // 256]
                    scale[row], codes[row] = candidates[chosen], q[chosen]
                    tight = True
                    break
            if tight:
                break
    if not tight:  # last resort, one row: fill the first tile, take one step off rare inputs
        for row in near.topk(24).indices.tolist():
            candidates = (scale[row] * .998 ** torch.arange(1, 400, device=DEVICE))[:, None]
            q = gptq_rows(x[[row]].repeat(399, 1), candidates)
            c = q[:, inverse]
            fits = (first_tile_excess(c, k_tile) <= 0) & (first_tile_excess(c, k_tile + 32) > 0)
            fits = fits.nonzero()[:, 0]
            if not len(fits):
                continue
            chosen = fits[0]
            values = c[chosen].clone()
            usage = importance[inverse]
            for a in range(k_tile, k, k_tile):
                tile = values[a:a + k_tile]
                least_used = torch.argsort(torch.where(tile == 0, torch.inf, usage[a:a + k_tile]))
                for columns in least_used.split(8):
                    if float(first_tile_excess(tile[None], k_tile)) <= 0:
                        break
                    tile[columns] -= tile[columns].sign()
            if (bool(overflowing_rows(values[None], k_tile).any())
                    or float(first_tile_excess(values[None], k_tile + 32)) <= 0):
                continue
            scale[row] = candidates[chosen]
            codes[row] = values[order]
            tight = True
            log("row trimmed", k, row, int((values != c[chosen]).sum()))
            break
    assert not overflowing_rows(codes[:, inverse], k_tile).any()
    return (codes[:, inverse].to(torch.int8).cpu(), scale.cpu()), rescaled or 0, tight


def quantize_layers(emulator, originals, sequences, layers, k_tiles):
    """Quantize the 4-bit matrices of some layers: ({NAME.q, NAME.s}, [(share rescaled, name)], not exact)."""
    emulator.use(originals)
    totals = hessians(emulator, sequences, layers)
    torch.cuda.empty_cache()
    log("hessians", layers)
    tensors, shares, loose = {}, [], []
    for name in emulator.linears:
        if emulator.npu[name][2] == 4 and layer_of(name) in layers:
            key = (layer_of(name), HESSIAN_OF[name.split(".")[-1]])
            (codes, scale), rescaled, tight = quantize(originals[name], totals[key], k_tiles[name])
            shares.append((rescaled / len(scale), name))
            if not tight:
                loose.append(name)
            tensors[name + ".q"], tensors[name + ".s"] = codes, scale
    return tensors, shares, loose


def training_split(answers):
    """Token sequences used for calibration: all but every fourteenth answer (the dev set of stage 2)."""
    return [p + a for i, (_, p, a, _) in enumerate(answers) if i % 14]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    emulator = Emulator(args.base)
    originals = load_originals(args.work)
    log("model ready")
    answers = json.loads((args.work / "calibration-answers.json").read_text())
    train = training_split(answers)
    log("train", len(train), sum(map(len, train)), "tokens; dev", len(answers) - len(train))
    k_tiles = compiled_k_tiles(args.base)
    log("K tiles of the base weights", sorted(set(k_tiles.values())))
    tensors, shares, loose = {}, [], []
    for layers in (range(0, 11), range(11, 22), range(22, 32)):
        part = quantize_layers(emulator, originals, train, layers, k_tiles)
        tensors.update(part[0])
        shares.extend(part[1])
        loose.extend(part[2])
        torch.cuda.empty_cache()
    groups = [group for group, _, _ in geometry(args.base)]
    bad = [group for group in groups if all(name in loose for name in group)]
    log("matrices without a filled row", len(loose), "groups that would change tile", len(bad), bad[:4])
    save_file(tensors, args.work / "v4.safetensors")
    shares.sort(reverse=True)
    log("rows rescaled: mean share %.3f" % np.mean([x for x, _ in shares]),
        [(round(x, 2), name) for x, name in shares[:4]])
    log("STAGE1 DONE")


if __name__ == "__main__":
    main()
