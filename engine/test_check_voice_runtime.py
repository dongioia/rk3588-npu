"""Local tests for check_voice_runtime.py.

The tests drive the checker through its CLI (subprocess) with small synthetic
pyproject.toml manifests: one requirement matched against a distribution
actually installed in the target interpreter, one against a distribution that
is absent, an incompatible constraint and a false marker. The interpreter
that runs these tests may be older than 3.11; the tests locate an existing
local interpreter with tomllib and packaging (standalone or vendored in pip)
and run the checker with it. Expected hashes and environment values are
compared against the real ones: the SHA-256 of the checker file and of the
manifest bytes, and machine, implementation, python and isolated probed from
the target interpreter itself. Nothing here touches the board, the network,
or imports any checked package.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "check_voice_runtime.py"

# Interpreter candidates, 3.11 first because the target environment uses the
# 3.11 series; then newer series; then whatever "python3" resolves to.
CANDIDATE_NAMES = (
    "python3.11",
    "python3.12",
    "python3.13",
    "python3.14",
    "python3",
)

# Exit 0 only on Python 3.11+ with tomllib and packaging (standalone or
# vendored in pip); the same fallback the checker uses.
_PROBE = """
import sys
if sys.version_info < (3, 11):
    raise SystemExit(1)
import tomllib  # noqa: F401
try:
    import packaging.requirements  # noqa: F401
    import packaging.specifiers  # noqa: F401
except ImportError:
    try:
        from pip._vendor import packaging  # noqa: F401
        from pip._vendor.packaging import requirements, specifiers  # noqa: F401
    except ImportError:
        raise SystemExit(1)
print("OK")
"""

# Real values of the target interpreter, probed instead of assumed: the first
# installed distribution with a plain version wins, preferring "pip" when
# present, so the synthetic manifest has a distribution that is really there.
_FACTS = r"""
import importlib.metadata as m
import platform
import re
import sys
best = None
for d in m.distributions():
    try:
        name = d.metadata["Name"]
        version = d.version
    except Exception:
        continue
    if not name or not re.match(r"^[0-9]+(\.[0-9]+)*$", version):
        continue
    if name.lower() == "pip":
        best = (name, version)
        break
    if best is None:
        best = (name, version)
print("machine=" + platform.machine())
print("implementation=" + platform.python_implementation())
print("python=" + platform.python_version())
print("isolated=" + ("true" if sys.prefix != sys.base_prefix else "false"))
print("dist=" + ((best[0] + " " + best[1]) if best else ""))
"""

ABSENT_DIST = "definitely-absent-dist-9x"


def _run(args, stdin_bytes=None):
    return subprocess.run(
        args,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )


def _find_interpreter():
    """Return the path of an existing local interpreter fit to run the checker."""
    candidates = []
    for name in CANDIDATE_NAMES:
        found = shutil.which(name)
        if found and found not in candidates:
            candidates.append(found)
    if sys.executable and sys.executable not in candidates:
        candidates.append(sys.executable)
    for path in candidates:
        proc = _run([path, "-IB", "-c", _PROBE])
        if proc.returncode == 0:
            return path
    return None


def _probe_facts(interpreter):
    proc = _run([interpreter, "-IB", "-c", _FACTS])
    if proc.returncode != 0:
        raise RuntimeError("facts probe failed: %r" % proc.stderr)
    facts = {}
    for line in proc.stdout.decode("utf-8").splitlines():
        key, _, value = line.partition("=")
        facts[key] = value
    return facts


def make_manifest(dependencies, requires_python=">=3.11", optional=None):
    lines = [
        "[project]",
        'name = "voice-runtime-synthetic"',
        'version = "0.1"',
    ]
    if requires_python is not None:
        lines.append('requires-python = "%s"' % requires_python)
    lines.append("dependencies = [")
    for dep in dependencies:
        lines.append('  "%s",' % dep)
    lines.append("]")
    if optional:
        lines.append("")
        lines.append("[project.optional-dependencies]")
        lines.append('dev = ["%s"]' % optional)
    lines.append("")
    return "\n".join(lines)


class CheckVoiceRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.interpreter = _find_interpreter()
        if cls.interpreter is None:
            raise unittest.SkipTest(
                "no local Python 3.11+ interpreter with tomllib and "
                "packaging found on PATH"
            )
        cls.facts = _probe_facts(cls.interpreter)
        dist = cls.facts.get("dist", "")
        cls.dist_name, _, cls.dist_version = dist.partition(" ")
        if not cls.dist_name:
            raise RuntimeError(
                "target interpreter has no installed distribution with a "
                "plain version to test against"
            )

    def run_checker(self, manifest_text, use_stdin=False):
        """Run the checker on a synthetic manifest; return the process."""
        if use_stdin:
            return _run(
                [self.interpreter, "-IB", str(CHECKER), "-"],
                stdin_bytes=manifest_text.encode("utf-8"),
            )
        tmp = tempfile.mkdtemp(prefix="voice-manifest-")
        path = Path(tmp) / "pyproject.toml"
        path.write_text(manifest_text, encoding="utf-8")
        return _run([self.interpreter, "-IB", str(CHECKER), str(path)])

    def rows_by_requirement(self, report):
        return {row["requirement"]: row for row in report["requirements"]}

    def test_report_fields_match_reality(self):
        dep = "%s==%s" % (self.dist_name, self.dist_version)
        text = make_manifest([dep])
        proc = self.run_checker(text)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8"))
        report = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(
            sorted(report),
            [
                "checker_sha256",
                "implementation",
                "isolated",
                "machine",
                "manifest_sha256",
                "python",
                "python_compatible",
                "requirements",
            ],
        )
        # Hashes compared against the real bytes.
        self.assertEqual(
            report["checker_sha256"],
            hashlib.sha256(CHECKER.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            report["manifest_sha256"],
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
        # Environment values compared against the values probed from the
        # interpreter that ran the checker.
        self.assertEqual(report["machine"], self.facts["machine"])
        self.assertEqual(report["implementation"], self.facts["implementation"])
        self.assertEqual(report["python"], self.facts["python"])
        self.assertEqual(
            report["isolated"], self.facts["isolated"] == "true"
        )
        self.assertTrue(report["python_compatible"])
        row = report["requirements"][0]
        self.assertEqual(row["requirement"], dep)
        self.assertEqual(row["version"], self.dist_version)
        self.assertEqual(row["status"], "satisfied")

    def test_satisfied_missing_incompatible_and_false_marker(self):
        deps = [
            "%s==%s" % (self.dist_name, self.dist_version),
            "%s>=9999.0" % self.dist_name,
            "%s>=1" % ABSENT_DIST,
            "%s>=1; python_version < '3.0'" % self.dist_name,
            "%s>=0; python_version >= '3'" % self.dist_name,
        ]
        proc = self.run_checker(make_manifest(deps))
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8"))
        report = json.loads(proc.stdout.decode("utf-8"))
        # One row per dependency, in manifest order.
        self.assertEqual(
            [row["requirement"] for row in report["requirements"]], deps
        )
        rows = self.rows_by_requirement(report)
        self.assertEqual(rows[deps[0]]["status"], "satisfied")
        self.assertEqual(rows[deps[0]]["version"], self.dist_version)
        self.assertEqual(rows[deps[1]]["status"], "incompatible")
        self.assertEqual(rows[deps[1]]["version"], self.dist_version)
        self.assertEqual(rows[deps[2]]["status"], "missing")
        self.assertIsNone(rows[deps[2]]["version"])
        # False marker: excluded, not checked.
        self.assertEqual(rows[deps[3]]["status"], "excluded")
        self.assertIsNone(rows[deps[3]]["version"])
        # True marker: checked like any other requirement.
        self.assertEqual(rows[deps[4]]["status"], "satisfied")

    def test_extras_separated_and_optional_not_checked(self):
        dep = "%s[audio]>=1" % self.dist_name
        proc = self.run_checker(
            make_manifest([dep], optional="%s>=1" % ABSENT_DIST)
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8"))
        report = json.loads(proc.stdout.decode("utf-8"))
        # The base distribution answers for the requirement with extras.
        self.assertEqual(len(report["requirements"]), 1)
        row = report["requirements"][0]
        self.assertEqual(row["requirement"], dep)
        self.assertEqual(row["version"], self.dist_version)
        self.assertEqual(row["status"], "satisfied")

    def test_requires_python_flagged_when_incompatible(self):
        dep = "%s>=1" % self.dist_name
        proc = self.run_checker(make_manifest([dep], requires_python=">=99"))
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8"))
        report = json.loads(proc.stdout.decode("utf-8"))
        self.assertFalse(report["python_compatible"])

    def test_manifest_read_from_stdin(self):
        dep = "%s==%s" % (self.dist_name, self.dist_version)
        text = make_manifest([dep])
        proc = self.run_checker(text, use_stdin=True)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8"))
        report = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(
            report["manifest_sha256"],
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(report["requirements"][0]["status"], "satisfied")

    def test_missing_file_exits_nonzero(self):
        proc = _run(
            [self.interpreter, "-IB", str(CHECKER), "/nonexistent/pyproject.toml"]
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr)

    def test_syntax_error_exits_nonzero(self):
        proc = self.run_checker("[project\nbroken = ")
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr)

    def test_manifest_without_project_table_exits_nonzero(self):
        proc = self.run_checker("[tool.other]\nx = 1\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr)

    def test_no_argument_exits_nonzero(self):
        proc = _run([self.interpreter, "-IB", str(CHECKER)])
        self.assertNotEqual(proc.returncode, 0)

    def test_help_exits_zero_on_every_interpreter(self):
        # The interpreter running these tests may be older than 3.11; --help
        # must still work there, and on the target interpreter.
        for interpreter in (sys.executable, self.interpreter):
            proc = _run([interpreter, "-IB", str(CHECKER), "--help"])
            self.assertEqual(
                proc.returncode, 0, "%s: %r" % (interpreter, proc.stderr)
            )
            self.assertIn("usage", proc.stdout.decode("utf-8").lower())


if __name__ == "__main__":
    unittest.main()