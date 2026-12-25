#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract what ask needs from a checkout of https://github.com/arxhr007/lxask: examples.py LXASK OUTPUT_DIR

Writes examples.txt (questions and commands for the table of guesses), prompt (lxask's system prompt) and
questions.txt (125 exam questions, 25 from each of five exams).
"""
import json
import random
import re
import sys
from pathlib import Path

root, output = Path(sys.argv[1]), Path(sys.argv[2])


def rows(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


pairs = [(r["question"], r["command"]) for r in rows("seed/generated_tasks.jsonl")]
pairs += [(s["task"], s["command"]) for r in rows("seed/generated_scenarios.jsonl") for s in r["steps"] if s.get("command")]
pairs += [(r["q"], r["reference"]) for r in rows("seed/generated_exec.jsonl")]
pairs += [(r["question"], r["command"]) for r in rows("seed/generated_fixes.jsonl")]
pairs = list(dict.fromkeys((q.strip().replace("\t", " "), c.strip()) for q, c in pairs if c and c.strip()))

source = (root / "rust/crates/lxask-core/src/prompt.rs").read_text()
system = re.search(r'ANSWER_SYSTEM: &str = "(.*?)";', source, re.S).group(1)

pick, questions = random.Random(7), []
for exam in ("everyday", "exec_tasks", "exec_heldout", "nl2bash_test", "tldr_heldout"):
    items = rows(f"evalsets/{exam}.jsonl")
    pick.shuffle(items)
    questions += [" ".join(r["q"].split()) for r in items[:25]]

output.mkdir(parents=True, exist_ok=True)
(output / "examples.txt").write_text("\0".join(f"{q}\t{c}" for q, c in pairs))
(output / "prompt").write_text(re.sub(r"\\\n\s*", "", system) + "\n")
(output / "questions.txt").write_text("\n".join(questions) + "\n")
print(len(pairs), "examples,", len(questions), "questions,", len({q for q, _ in pairs} & set(questions)), "in both")
