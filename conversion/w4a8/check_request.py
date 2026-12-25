# SPDX-License-Identifier: MIT
"""Run one fixed request in the emulator and compare the greedy tokens with those the NPU produced.

usage: check_request.py --base BASE_CHECKPOINT --prompt-ids P.json --reference-ids R.json [SET.safetensors ..]

P.json is a list of prompt token ids (or a list holding that list), R.json the list of reference ids.
Without weight sets the base NPU weights are checked.
"""
import argparse
import json
from pathlib import Path

import torch

from emulator import DEVICE, Emulator


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--prompt-ids", required=True, type=Path)
    parser.add_argument("--reference-ids", required=True, type=Path)
    parser.add_argument("weights", nargs="*", type=Path)
    args = parser.parse_args()
    prompt = json.loads(args.prompt_ids.read_text())
    prompt = prompt[0] if isinstance(prompt[0], list) else prompt
    reference = json.loads(args.reference_ids.read_text())
    emulator = Emulator(args.base)
    emulator.a8 = True
    ends = [emulator.token_id("<|im_end|>"), emulator.token_id("<|endoftext|>")]
    for path in args.weights or [None]:
        emulator.load_set(path)
        out = emulator.model.generate(input_ids=torch.tensor([prompt], device=DEVICE), do_sample=False,
                                      max_new_tokens=len(reference), eos_token_id=ends)
        out = out[0, len(prompt):].tolist()
        same = next((i for i, (a, b) in enumerate(zip(out, reference)) if a != b),
                    min(len(out), len(reference)))
        label = path.name if path else "base"
        print(label, "tokens", len(out), "equal to the reference up to", same, flush=True)


if __name__ == "__main__":
    main()
