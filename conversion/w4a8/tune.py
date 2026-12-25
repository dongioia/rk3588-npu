# SPDX-License-Identifier: MIT
"""Step 4 (stage 2): the codes stay fixed and one multiplier per 4-bit matrix row is trained, so that the
quantized model, activation rounding included, imitates the next-token distribution of the original.
The epoch with the lowest KL on the held-out tasks is saved as WORK/v4t.safetensors.

Training can raise a scale but the codes do not change, so the tile geometry is preserved.

usage: tune.py --base BASE_CHECKPOINT --work WORK [--stage1 v4] [--epochs 3] [--lr 1e-3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from emulator import DEVICE, Emulator, load_originals, log


def batches(sequences, indices, cap):
    """Indices sorted by length, grouped so that rows times longest length stays within cap."""
    result, current = [], []
    for i in sorted(indices, key=lambda i: len(sequences[i][0])):
        if current and (len(current) + 1) * len(sequences[i][0]) > cap:
            result.append(current)
            current = []
        current.append(i)
    return result + [current]


def hidden_states(emulator, sequences, batch):
    """Last hidden states at the positions that predict the answer tokens of each sequence."""
    n = max(len(sequences[i][0]) for i in batch)
    ids = torch.tensor([sequences[i][0] + [0] * (n - len(sequences[i][0])) for i in batch], device=DEVICE)
    h = emulator.model.model(input_ids=ids, use_cache=False).last_hidden_state
    return [h[j, sequences[i][1] - 1:len(sequences[i][0]) - 1] for j, i in enumerate(batch)]


def round_straight_through(module, inputs):
    """A8 activation rounding with a straight-through gradient."""
    x = inputs[0]
    step = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return (x + (torch.round(x.detach() / step) * step - x.detach()),)


def add_multipliers(emulator):
    """One trainable multiplier per row of every 4-bit matrix; all other parameters are frozen."""
    for parameter in emulator.model.parameters():
        parameter.requires_grad_(False)
    names = [name for name in emulator.linears if emulator.npu[name][2] == 4]
    multipliers = {name: torch.nn.Parameter(torch.ones(emulator.linears[name].weight.shape[0], device=DEVICE))
                   for name in names}
    for name in names:
        emulator.linears[name].register_forward_hook(lambda module, inputs, y, m=multipliers[name]: y * m)
    for module in emulator.linears.values():
        module._forward_pre_hooks.clear()
        module.register_forward_pre_hook(round_straight_through)
    return multipliers


class Distillation:
    """KL(original || quantized) over the answer tokens. The original's hidden states are computed once."""

    def __init__(self, emulator, originals, sequences):
        self.emulator, self.sequences = emulator, sequences
        emulator.a8 = False
        emulator.use(originals)
        self.teacher = {}
        for batch in batches(sequences, range(len(sequences)), 9000):
            for i, h in zip(batch, hidden_states(emulator, sequences, batch)):
                self.teacher[i] = h.half().cpu()
        self.head = originals["lm_head"].to(DEVICE).half()

    def _kl_sum(self, hidden, teacher):
        t = (teacher.to(DEVICE) @ self.head.T).float().log_softmax(-1)
        s = self.emulator.linears["lm_head"](hidden).log_softmax(-1)
        return (t.exp() * (t - s)).sum(-1).sum()

    def total(self, batch, gradient):
        """(sum of the KL, number of tokens) of one batch."""
        hidden = torch.cat(hidden_states(self.emulator, self.sequences, batch))
        teacher = torch.cat([self.teacher[i] for i in batch])
        loss = 0.
        for a in range(0, len(hidden), 384):
            h, t = hidden[a:a + 384], teacher[a:a + 384]
            part = checkpoint(self._kl_sum, h, t, use_reentrant=False) if gradient else self._kl_sum(h, t)
            loss = loss + part
        return loss, len(hidden)

    def mean(self, indices):
        parts = [self.total(batch, False) for batch in batches(self.sequences, indices, 6000)]
        return float(sum(a for a, _ in parts)) / sum(n for _, n in parts)


def load_sequences(work):
    """[(token ids, prompt length)] and the indices of the train, dev and held-out sequences."""
    answers = json.loads((work / "calibration-answers.json").read_text())
    sequences = [(p + a, len(p)) for _, p, a, _ in answers]
    dev = [i for i in range(len(sequences)) if i % 14 == 0]
    train = [i for i in range(len(sequences)) if i % 14]
    # Tasks absent from training: they choose the epoch.
    heldout = json.loads((work / "heldout-answers.json").read_text())
    held = [(p + a, len(p)) for v in heldout.values() for p, a in v]
    held_indices = list(range(len(sequences), len(sequences) + len(held)))
    return sequences + held, train, dev, held_indices


def tune(emulator, originals, work, source, epochs, lr):
    """Train the multipliers of the weight set WORK/source.safetensors and save WORK/source + "t"."""
    sequences, train, dev, held = load_sequences(work)
    distillation = Distillation(emulator, originals, sequences)
    del originals
    log("teacher states", sum(len(x) for x in distillation.teacher.values()), "answer tokens")
    source_path = work / f"{source}.safetensors"
    emulator.load_set(source_path)
    torch.cuda.empty_cache()
    multipliers = add_multipliers(emulator)

    def score():
        return distillation.mean(held), distillation.mean(dev)

    for label, path in (("base", None), (source, source_path)):  # the last one loaded is the one trained
        emulator.load_set(path)
        result = score()
        log(f"KL {label} held {result[0]:.4f} dev {result[1]:.4f}")
    best = result[0]

    def save():
        tensors = load_file(source_path)
        tensors = {k: (v * multipliers[k[:-2]].detach().cpu()[:, None]).contiguous() if k.endswith(".s") else v
                   for k, v in tensors.items()}
        save_file(tensors, work / f"{source}t.safetensors")

    emulator.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    emulator.model.train()
    optimizer = torch.optim.Adam(multipliers.values(), lr=lr, betas=(.9, .99))
    groups = batches(sequences, train, 3600)
    steps = epochs * len(groups)
    step = 0
    torch.manual_seed(3)
    for epoch in range(epochs):
        losses = []
        for j in torch.randperm(len(groups)).tolist():
            for group in optimizer.param_groups:  # warm-up over 10 steps, cosine decay to 5 %
                cosine = .5 * (1 + np.cos(np.pi * step / steps))
                group["lr"] = lr * min(1, (step + 1) / 10) * (.05 + .95 * cosine)
            with torch.enable_grad():
                loss, n = distillation.total(groups[j], True)
                (loss / n).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append(float(loss) / n)
            if step in (1, 10) or step % 30 == 0:
                memory = torch.cuda.max_memory_allocated() / 1e9
                log(f"step {step}/{steps} KL {np.mean(losses[-30:]):.4f} GPU GB {memory:.1f}")
        emulator.model.eval()
        result = score()
        emulator.model.train()
        low = min(float(x.min()) for x in multipliers.values())
        high = max(float(x.max()) for x in multipliers.values())
        log(f"epoch {epoch + 1} train {np.mean(losses):.4f} held {result[0]:.4f} dev {result[1]:.4f} "
            f"multipliers {low:.3f}..{high:.3f}")
        if result[0] < best:
            best = result[0]
            save()
            log("saved")
    log("STAGE2 DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--stage1", default="v4", help="name of the stage 1 set in WORK")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    emulator = Emulator(args.base)
    tune(emulator, load_originals(args.work), args.work, args.stage1, args.epochs, args.lr)


if __name__ == "__main__":
    main()
