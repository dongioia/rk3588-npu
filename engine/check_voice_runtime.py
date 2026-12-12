#!/usr/bin/env python3
"""Compare the base dependencies of a manifest with the installed distributions.

The manifest is a pyproject.toml file (PEP 621). This checker reads the
[project].dependencies entries, evaluates their PEP 508 markers against the
current environment, and checks the PEP 440 version constraints against the
distributions installed in the interpreter that runs the checker. Extras in a
requirement are separated: the distribution lookup uses the base name only,
and [project.optional-dependencies] is not part of the base set. Distribution
metadata is read with importlib.metadata; the checked packages are never
imported.

Usage:
  check_voice_runtime.py PATH    # PATH is a pyproject.toml file
  check_voice_runtime.py -       # read the manifest from stdin

The report is JSON on stdout. It carries checker_sha256, manifest_sha256,
machine, implementation, python, isolated, python_compatible and
requirements: one row per dependency with requirement, version (installed
version or null) and status. Status is "satisfied", "missing", "incompatible"
or "excluded" (the PEP 508 marker evaluates to false).

Exit status: 0 on success, 1 on read or parse errors (including an invalid
manifest), 2 on usage errors. Python 3.11 or newer is required; "packaging"
is used when importable, otherwise the copy vendored in pip.
"""

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path
from typing import NoReturn

MIN_PYTHON = (3, 11)
ERROR = 1


def _fail(message) -> NoReturn:
    """Print an error on stderr and exit non-zero."""
    print("error: %s" % message, file=sys.stderr)
    raise SystemExit(ERROR)


def _canonical(name):
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="check_voice_runtime.py",
        description=(
            "Compare the base dependencies of a pyproject.toml manifest "
            "with the distributions installed in the interpreter that runs "
            "this script. The checked packages are never imported."
        ),
    )
    parser.add_argument(
        "manifest",
        help="path to a pyproject.toml manifest, or '-' to read it from stdin",
    )
    return parser


def _read_manifest(manifest_arg):
    """Return the manifest bytes, exiting non-zero on read errors."""
    if manifest_arg == "-":
        return sys.stdin.buffer.read()
    try:
        return Path(manifest_arg).read_bytes()
    except OSError as exc:
        _fail("cannot read manifest %r: %s" % (manifest_arg, exc))


def _load_packaging():
    """Return (Requirement, SpecifierSet, InvalidRequirement).

    Prefer a standalone "packaging" install; fall back to the copy vendored
    in pip, which ships with every pip installation.
    """
    try:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.specifiers import SpecifierSet
        return Requirement, SpecifierSet, InvalidRequirement
    except ImportError:
        pass
    try:
        from pip._vendor.packaging.requirements import (
            InvalidRequirement,
            Requirement,
        )
        from pip._vendor.packaging.specifiers import SpecifierSet
        return Requirement, SpecifierSet, InvalidRequirement
    except ImportError:
        _fail(
            "packaging is required: install it or run under an interpreter "
            "that has pip (its vendored packaging is used)"
        )


def _installed_versions():
    """Map normalized distribution name to installed version (metadata only)."""
    from importlib import metadata

    versions = {}
    for dist in metadata.distributions():
        try:
            name = dist.metadata["Name"]
            version = dist.version
        except Exception:
            continue
        if name:
            versions[_canonical(name)] = version
    return versions


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    # "--help" and usage errors are handled by argparse above, so this script
    # stays runnable (and self-describing) on interpreters older than 3.11;
    # the actual check needs tomllib, which arrived in 3.11.
    if sys.version_info < MIN_PYTHON:
        _fail(
            "Python 3.11 or newer is required (found %d.%d): tomllib is "
            "not available on older interpreters" % sys.version_info[:2]
        )

    import tomllib

    data = _read_manifest(args.manifest)
    manifest_sha256 = hashlib.sha256(data).hexdigest()

    try:
        manifest = tomllib.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        _fail("manifest is not valid UTF-8")
    except tomllib.TOMLDecodeError as exc:
        _fail("manifest syntax error: %s" % exc)

    project = manifest.get("project")
    if not isinstance(project, dict):
        _fail("manifest has no [project] table")
    dependencies = project.get("dependencies", [])
    if not isinstance(dependencies, list) or not all(
        isinstance(item, str) for item in dependencies
    ):
        _fail("[project].dependencies must be a list of strings")

    Requirement, SpecifierSet, InvalidRequirement = _load_packaging()

    requires_python = project.get("requires-python")
    if requires_python is None:
        python_compatible = True
    elif isinstance(requires_python, str):
        try:
            python_compatible = SpecifierSet(requires_python).contains(
                platform.python_version()
            )
        except Exception as exc:
            _fail("invalid requires-python %r: %s" % (requires_python, exc))
    else:
        _fail("[project].requires-python must be a string")

    try:
        installed = _installed_versions()
    except Exception as exc:
        _fail("cannot read installed distribution metadata: %s" % exc)

    rows = []
    for dep in dependencies:
        try:
            req = Requirement(dep)
        except InvalidRequirement as exc:
            _fail("invalid PEP 508 requirement %r: %s" % (dep, exc))
        if req.marker is not None and not req.marker.evaluate():
            # Not applicable on this platform: reported, not checked.
            rows.append(
                {"requirement": dep, "version": None, "status": "excluded"}
            )
            continue
        # Extras are separated: the lookup uses the base distribution name.
        version = installed.get(_canonical(req.name))
        if version is None:
            status = "missing"
        else:
            # prereleases=True: the installed version is taken as it is; we
            # only check whether the PEP 440 constraint admits it.
            status = (
                "satisfied"
                if req.specifier.contains(version, prereleases=True)
                else "incompatible"
            )
        rows.append({"requirement": dep, "version": version, "status": status})

    report = {
        "checker_sha256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()
        ).hexdigest(),
        "manifest_sha256": manifest_sha256,
        "machine": platform.machine(),
        "implementation": platform.python_implementation(),
        "python": platform.python_version(),
        "isolated": sys.prefix != sys.base_prefix,
        "python_compatible": python_compatible,
        "requirements": rows,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())