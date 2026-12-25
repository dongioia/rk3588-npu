# SPDX-License-Identifier: MIT
"""Helpers shared by both exams: answer parsing, sample builders and the shell sandbox."""

import json
import os
import re
import shutil
import subprocess

IMAGE = os.environ.get("EVAL_IMAGE", "rk3588-npu-eval")


def tool(name, desc, /, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                "required": list(props),
            },
        },
    }


WEATHER = [tool("get_weather", "Get the current weather for a city", city="City name")]
FILES = [
    tool("list_dir", "List the files in a directory", path="Absolute path of the directory"),
    tool("read_file", "Read a text file", path="Absolute path of the file"),
]
EVENT = [
    tool(
        "create_event",
        "Create a calendar event",
        title="Event title",
        date="Date as YYYY-MM-DD",
        time="Time as HH:MM, 24 hours",
    )
]


def args(call):
    a = call["function"].get("arguments") or "{}"
    try:
        return a if isinstance(a, dict) else json.loads(a)
    except ValueError:
        return {}


def words(s):
    return len(re.findall(r"[^\W_]+(?:['’.,:][^\W_]+)*", s))


def language(s):
    t = re.findall(r"[a-zàèéìòù]+", s.lower())
    it = sum(
        w
        in {
            "il",
            "la",
            "di",
            "che",
            "è",
            "e",
            "un",
            "una",
            "per",
            "non",
            "con",
            "del",
            "della",
            "le",
            "i",
            "gli",
            "sono",
            "in",
        }
        for w in t
    )
    en = sum(
        w in {"the", "of", "and", "is", "a", "to", "for", "with", "in", "are", "it", "was", "not", "by", "on"}
        for w in t
    )
    return "it" if it > en else "en"


def first_command(s):
    """(command, only_command): the first fenced block, else inline code, else the whole answer."""
    s = s.strip()
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", s, re.S)
    if m:
        cmd, rest = m.group(1), (s[: m.start()] + s[m.end() :]).strip()
    else:
        m = re.search(r"`([^`\n]+)`", s)
        cmd, rest = (m.group(1), (s[: m.start()] + s[m.end() :]).strip()) if m else (s, "")
    lines = [
        re.sub(r"^\s*\$ ", "", x)
        for x in cmd.strip().splitlines()
        if x.strip() and not x.strip().startswith("#")
    ]
    return "\n".join(lines), not rest


def sample(s="", *calls):
    """A one-turn answer, as the self tests feed it to the graders."""
    return [
        {
            "text": s,
            "calls": [{"id": "1", "function": {"name": a, "arguments": json.dumps(b)}} for a, b in calls],
            "finish": "stop",
            "out": 0,
        }
    ]


def norm(s):
    return [" ".join(x.split()) for x in s.splitlines() if x.strip()]


def text(f):  # an answer that never ends is not an answer
    return lambda turns: (
        turns[-1]["finish"] != "length" and bool(f(turns[-1]["text"].strip())),
        ("CUT " if turns[-1]["finish"] == "length" else "")
        + turns[-1]["text"].strip()[:110].replace("\n", " / "),
    )


def shown(turns):
    return [(c["function"]["name"], args(c)) for t in turns for c in t["calls"]]


def nums(s):
    return re.findall(r"\d+(?:[.,]\d+)?", s)


class SandboxError(RuntimeError):
    """Docker itself failed. This says nothing about the answer being graded."""


def check_sandbox():
    """Stop early with a clear message when shell answers cannot be executed."""
    if not shutil.which("docker"):
        raise SandboxError("docker is required to grade shell answers and was not found")
    probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, text=True)
    if probe.returncode:
        raise SandboxError(
            f"cannot use the image {IMAGE!r}: {probe.stderr.strip()[:200]}\n"
            f"build it with: docker build -t {IMAGE} evaluation"
        )


def container(script, seconds, wait):
    """Run a script in a throwaway container with no network and no mounts. Return its output."""
    p = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--memory",
            "512m",
            "--pids-limit",
            "200",
            IMAGE,
            "timeout",
            str(seconds),
            "bash",
        ],
        input=script,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=wait,
    )
    if p.returncode == 125:
        raise SandboxError("docker run failed: " + p.stderr.strip()[:300])
    return p.stdout.strip()


def safe(check, turns):
    try:
        ok, why = check(turns)
    except SandboxError:
        raise
    except Exception as e:
        ok, why = False, f"unusable answer: {type(e).__name__} {turns[-1]['text'][:60]!r}"
    return bool(ok), why
