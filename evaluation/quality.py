#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run the two exams against an OpenAI-compatible chat endpoint and grade the answers.

    quality.py selftest
    quality.py run --base-url http://127.0.0.1:8080 --out answers.json [--exam 1] [--only ids]
    quality.py grade answers.json [more.json ...] [--out grades.json]

Shell answers are executed only inside a container without network and without mounts.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common
import exam1
import exam2

EXAMS = {"1": exam1, "2": exam2}
KINDS = ("shell", "tools", "text", "answer")
BUSY = (429, 502, 503, 504)  # the server did not answer the question, so nothing is recorded


def save(path, data):
    """Write the whole file, then rename it, so that an interrupted run stays readable."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path)


def http(base_url, path, body=None, timeout=600):
    base = base_url.rstrip("/").removesuffix("/v1")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(base + path, data, headers), timeout=timeout) as r:
        return json.load(r)


def request_body(model, messages, tools, extra):
    """The request used for the published answers. --extra adds fields, or removes them with null."""
    body = dict(model=model, messages=messages, temperature=0, seed=1, max_tokens=900,
                cache_prompt=False, enable_thinking=False, rocket_batch_tail="auto")
    if tools:
        body["tools"] = tools
    body.update(extra)
    return {k: v for k, v in body.items() if v is not None}


def chat(base_url, body, timeout):
    """One turn. A request the server rejects is an answer, a server that is away is not."""
    began = time.monotonic()
    try:
        data = http(base_url, "/v1/chat/completions", body, timeout)
    except urllib.error.HTTPError as e:
        if e.code in BUSY or e.code in (401, 403, 404):
            raise
        with e:
            detail = e.read(2000).decode(errors="replace")
        return dict(text="", think="", calls=[], finish="error", out=0, status=e.code,
                    error=detail, s=time.monotonic() - began)
    choice = data["choices"][0]
    message, usage = choice["message"], data.get("usage") or {}
    return {"text": message.get("content") or "", "think": message.get("reasoning_content") or "",
            "calls": message.get("tool_calls") or [], "finish": choice["finish_reason"],
            "in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0),
            "s": time.monotonic() - began}


def ask(base_url, model, prompt, tools, reply, extra, timeout):
    """One item: a first turn and, when a tool result is scripted and a tool was called, a second."""
    messages = [{"role": "user", "content": prompt}]
    turns = [chat(base_url, request_body(model, messages, tools, extra), timeout)]
    if reply and turns[0]["calls"]:
        call = turns[0]["calls"][0]
        call_id = call.get("id") or "0"
        messages = messages + [
            {"role": "assistant", "content": turns[0]["text"], "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": reply},
        ]
        turns.append(chat(base_url, request_body(model, messages, tools, extra), timeout))
    return turns


def selected(exam, only):
    """Jobs of the chosen exams, optionally restricted to item ids (hidden.it) or task ids (hidden)."""
    jobs = [job for name, module in EXAMS.items() if exam in (None, name) for job in module.jobs()]
    if not only:
        return jobs
    wanted = {i for value in only for i in value.replace(",", " ").split()}
    chosen = [j for j in jobs if j[0] in wanted or j[0].rsplit(".", 1)[0] in wanted]
    unknown = wanted - {j[0] for j in chosen} - {j[0].rsplit(".", 1)[0] for j in chosen}
    if unknown:
        raise SystemExit("unknown ids: " + " ".join(sorted(unknown)))
    return chosen


def run(base_url, out, exam=None, only=None, model=None, extra=None, timeout=600):
    """One pass without retries. Each answer is saved at once; existing answers are not asked again."""
    jobs = selected(exam, only)
    out = Path(out)
    answers = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    todo = [j for j in jobs if j[0] not in answers]
    if todo and not model:
        model = http(base_url, "/v1/models", timeout=30)["data"][0]["id"]
    print(f"{len(jobs) - len(todo)} answers already in {out}, {len(todo)} to ask", flush=True)
    for key, prompt, tools, reply in todo:
        answers[key] = ask(base_url, model, prompt, tools, reply, extra or {}, timeout)
        save(out, answers)
        turns = answers[key]
        print(key, [t["out"] for t in turns], f"{sum(t['s'] for t in turns):.1f} s", flush=True)
    return answers


def grade_exam(module, runs):
    """{run name: {item id: verdict}} for the items of one exam that each run answered."""
    todo = [(name, item) for name, answers in runs.items() for item in module.items() if item[0] in answers]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda x: common.safe(x[1][2], runs[x[0]][x[1][0]]), todo))
    grades = {name: {} for name in runs}
    for (name, (key, kind, _)), (ok, why) in zip(todo, got):
        grades[name][key] = {"pass": ok, "why": why, "kind": kind}
    return grades


def summary(module, name, answers, grades):
    """The summary lines of one exam for one run."""
    ids = {job[0] for job in module.jobs()}
    answers = {k: v for k, v in answers.items() if k in ids}

    def passed(test):
        return sum(v["pass"] for k, v in grades.items() if test(k, v))

    total = len(module.TASKS)
    by_kind = "  ".join(
        f"{kind} {passed(lambda k, v: v['kind'] == kind)}/{sum(v['kind'] == kind for v in grades.values())}"
        for kind in KINDS
    )
    tokens = sum(t["out"] for turns in answers.values() for t in turns)
    lines = [
        f"\n== {name}: {passed(lambda k, v: True)}/{len(grades)}  "
        f"IT {passed(lambda k, v: k.endswith('.it'))}/{total}  "
        f"EN {passed(lambda k, v: k.endswith('.en'))}/{total}  {by_kind}  tokens {tokens}",
        f"  English answer to an Italian request: {module.english_replies(answers, grades)}",
    ]
    lines += [f"  FAIL {k} {v['why'][:200]}" for k, v in grades.items() if not v["pass"]]
    return lines


def grade(files, out=None):
    paths = [Path(f) for f in files]
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in paths}
    if len(runs) != len(paths):
        raise SystemExit("answer files need different names: the file name labels the run")
    out = Path(out) if out else paths[0].parent / "grades.json"
    if out.resolve() in [p.resolve() for p in paths]:
        raise SystemExit(f"{out} is an answer file, choose another --out")
    common.check_sandbox()
    verdicts = {name: {} for name in runs}
    for number, module in EXAMS.items():
        ids = {key for key, _, _ in module.items()}
        present = {name: answers for name, answers in runs.items() if ids & answers.keys()}
        if not present:
            continue
        print(f"\n# exam {number}")
        for name, grades in grade_exam(module, present).items():
            verdicts[name].update(grades)
            print("\n".join(summary(module, name, present[name], grades)))
    save(out, verdicts)
    print(f"\nverdicts written to {out}")
    return verdicts


def selftest(shell=True):
    """Check every grader against its reference answers. Without shell, sandbox cases are left out."""
    if shell:
        common.check_sandbox()
    wrong = 0
    for number, module in EXAMS.items():
        cases = list(module.samples())
        if not shell:
            kinds = {task[0]: task[1] for task in module.TASKS}
            cases = [c for c in cases if kinds[c[0].split()[0]] != "shell"]
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda c: common.safe(c[1], c[2]), cases))
        bad = [(label, why) for (label, _, _, want), (ok, why) in zip(cases, got) if ok != want]
        for label, why in bad:
            print("WRONG", label, why)
        wrong += len(bad)
        kinds = {kind: sum(task[1] == kind for task in module.TASKS) for kind in KINDS}
        print(f"exam {number}: tasks {len(module.TASKS)} {kinds}")
        print(f"selftest {f'{len(bad)} wrong' if bad else 'OK'} {len(cases)} cases")
    return wrong


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selftest", help="check the graders against their reference answers")
    r = commands.add_parser("run", help="ask the questions and save the answers")
    r.add_argument("--base-url", required=True, help="for example http://127.0.0.1:8080")
    r.add_argument("--out", required=True, help="answer file, resumed if it exists")
    r.add_argument("--exam", choices=sorted(EXAMS), help="default: both")
    r.add_argument("--only", nargs="+", help="item ids such as hidden.it, or task ids such as hidden")
    r.add_argument("--model", help="default: the first model of /v1/models")
    r.add_argument("--extra", type=json.loads, default={}, help="JSON object merged into each request")
    r.add_argument("--timeout", type=float, default=600, help="seconds for each request")
    g = commands.add_parser("grade", help="grade answer files")
    g.add_argument("answers", nargs="+")
    g.add_argument("--out", help="verdict file, default grades.json next to the first answer file")
    return parser.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    try:
        if a.command == "selftest":
            return 1 if selftest() else 0
        if a.command == "grade":
            grade(a.answers, a.out)
        else:
            run(a.base_url, a.out, a.exam, a.only, a.model, a.extra, a.timeout)
    except common.SandboxError as e:
        raise SystemExit(f"error: {e}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise SystemExit(f"error: the server did not answer ({e}). Saved answers are kept: run again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
