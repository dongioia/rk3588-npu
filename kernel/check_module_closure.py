"""Compare a full modules.dep with the modules.dep of a module subset.

Usage: check_module_closure.py FULL SUBSET
Both files hold depmod records "target.ko: dep.ko dep.ko ...". Exit 0 when
both graphs are non-empty and unambiguous, every path is a valid relative
.ko path, every dependency names a module of its own graph and every
selected module carries exactly the dependencies of the full graph.
Success prints one module path per line; any failure prints on stderr
and exits 1.
"""
import argparse
import sys
from pathlib import Path

MODULE_SUFFIX = ".ko"
SPECIAL_PARTS = (".", "..")


def check_path(where, name):
    """Return the validated module path of one depmod field."""
    if not name.endswith(MODULE_SUFFIX) or name == MODULE_SUFFIX:
        raise ValueError(f"{where}: {name!r} is not a .ko path")
    if name.startswith("/") or "\\" in name:
        raise ValueError(f"{where}: {name!r} is not a relative posix path")
    if any(char.isspace() or not char.isprintable() for char in name):
        raise ValueError(f"{where}: {name!r} holds whitespace or control chars")
    for part in name.split("/"):
        if part == "" or part in SPECIAL_PARTS:
            raise ValueError(f"{where}: {name!r} has an empty, dot or dot-dot "
                             f"path component")
    return name


def parse_graph(path, label):
    """Return target -> dependencies for one modules.dep file."""
    graph = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        where = f"{label} line {lineno}"
        if not line.strip():
            raise ValueError(f"{where}: empty record")
        target, separator, rest = line.partition(":")
        if not separator:
            raise ValueError(f"{where}: no ':' separator")
        target = check_path(where, target)
        if target in graph:
            raise ValueError(f"{where}: duplicate target {target}")
        deps = []
        for field in rest.split():
            deps.append(check_path(where, field))
        if len(set(deps)) != len(deps):
            raise ValueError(f"{where}: repeated dependency of {target}")
        graph[target] = set(deps)
    return graph


def check_closed(label, graph):
    """Require every dependency of a graph to name a module of that graph."""
    if not graph:
        raise ValueError(f"{label}: no module in the graph")
    for target in sorted(graph):
        for dep in sorted(graph[target]):
            if dep not in graph:
                raise ValueError(f"{label}: {dep} needed by {target} "
                                 f"is not a module of that graph")


def check_selection(full, subset):
    """Require every selected module to keep the dependencies of full."""
    for target in sorted(subset):
        if target not in full:
            raise ValueError(f"subset: {target} is not in the full graph")
        missing = sorted(full[target] - subset[target])
        extra = sorted(subset[target] - full[target])
        if missing or extra:
            raise ValueError(
                f"subset: {target} dependencies differ "
                f"(missing {', '.join(missing) or 'none'}, "
                f"extra {', '.join(extra) or 'none'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path, help="modules.dep of the build")
    parser.add_argument("subset", type=Path, help="modules.dep of the subset")
    args = parser.parse_args()
    try:
        full = parse_graph(args.full, "full")
        subset = parse_graph(args.subset, "subset")
        check_closed("full", full)
        check_closed("subset", subset)
        check_selection(full, subset)
    except (OSError, ValueError) as error:
        print(f"check_module_closure: {error}", file=sys.stderr)
        return 1
    for target in subset:
        sys.stdout.write(target + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
