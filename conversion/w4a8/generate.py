# SPDX-License-Identifier: MIT
"""Step 2: the original model answers the prompts, in batches, greedy, without activation rounding.

Writes WORK/calibration-answers.json, a list of [kind, prompt ids, answer ids, finish reason], and
WORK/heldout-answers.json, {set name: [[prompt ids, answer ids], ...]}. Existing files are kept.

usage: generate.py --base BASE_CHECKPOINT --work WORK
"""
import argparse
import json
from pathlib import Path

import torch

import prompts
from emulator import DEVICE, Emulator, load_originals, log


def left_pad(emulator, sequences):
    """(input ids, attention mask), padded on the left."""
    n = max(map(len, sequences))
    pad = emulator.tokenizer.pad_token_id
    ids = torch.tensor([[pad] * (n - len(s)) + s for s in sequences], device=DEVICE)
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in sequences], device=DEVICE)
    return ids, mask


def generate_batch(emulator, sequences, cap):
    """Greedy continuation of each prompt: [(answer ids, "stop" or "length")]."""
    ids, mask = left_pad(emulator, sequences)
    end = emulator.token_id("<|im_end|>")
    out = emulator.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=cap, do_sample=False,
                                  use_cache=True, eos_token_id=end,
                                  pad_token_id=emulator.tokenizer.pad_token_id)
    result = []
    for row in out[:, ids.shape[1]:].tolist():
        result.append((row[:row.index(end) + 1], "stop") if end in row else (row, "length"))
    return result


def calibration_answers(emulator, cap=380):
    """Batches of one kind, at most 48 prompts and 9000 padded prompt tokens."""
    items = [(kind, emulator.prompt(messages, tools)) for kind, messages, tools in prompts.CALIBRATION]
    order = sorted(range(len(items)), key=lambda i: (items[i][0], len(items[i][1])))
    result, group = [None] * len(items), []

    def flush():
        for i, (ids, finish) in zip(group, generate_batch(emulator, [items[i][1] for i in group], cap)):
            result[i] = (items[i][0], items[i][1], ids, finish)
        group.clear()
        torch.cuda.empty_cache()
        done = [x for x in result if x]
        log("answers", len(done), "tokens", sum(len(x[1]) + len(x[2]) for x in done))

    for i in order:
        if group and (items[group[0]][0] != items[i][0] or len(group) == 48
                      or (len(group) + 1) * len(items[i][1]) > 9000):
            flush()
        group.append(i)
    flush()
    return result


def heldout_answers(emulator, questions, cap=260):
    """Answers of one held-out set, in batches of 32 prompts of similar length."""
    items = [emulator.prompt([{"role": "user", "content": q}]) for q in questions]
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    result = [None] * len(items)
    for start in range(0, len(order), 32):
        group = order[start:start + 32]
        for i, (ids, _) in zip(group, generate_batch(emulator, [items[i] for i in group], cap)):
            result[i] = (items[i], ids)
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    emulator = Emulator(args.base)
    emulator.use(load_originals(args.work))
    log("model ready")
    heldout = args.work / "heldout-answers.json"
    if not heldout.exists():
        answers = {name: heldout_answers(emulator, questions) for name, questions in prompts.HELD_OUT.items()}
        heldout.write_text(json.dumps(answers))
        log("held-out tokens", {k: sum(len(p) + len(a) for p, a in v) for k, v in answers.items()})
    calibration = args.work / "calibration-answers.json"
    if not calibration.exists():
        calibration.write_text(json.dumps(calibration_answers(emulator)))


if __name__ == "__main__":
    main()
