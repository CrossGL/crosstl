"""Check the measurements a successful scheduled job is about to upload."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row.get("outcome"):
                raise ValueError(f"Missing outcome in {path}")
            yield row


def _summary(folder: Path) -> dict:
    return json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def corpus(folder: Path, targets: set[str]) -> None:
    """Every source unit should have an outcome for each target on this leg."""
    expected = _summary(folder)["units"]
    if type(expected) is not int or expected < 1:
        raise ValueError("No corpus units measured")
    units = defaultdict(set)
    for row in _rows(folder / "results.jsonl"):
        units[row["target"]].add((row["slice"], row["unit"]))
    for target in sorted(targets):
        count = len(units[target])
        if count != expected:
            raise ValueError(f"Corpus measured {count}/{expected} units for {target}")


def conformance(folder: Path, targets: set[str], cases) -> None:
    """Check permanent cases without requiring specific generated inputs or runtimes."""
    routes = {"translated": ("strict", "relaxed"), "reference": ("strict",)}
    for route, configs in routes.items():
        measured = {
            (row["case"], row["target"], row["config"])
            for row in _rows(folder / route / "results.jsonl")
            if row["route"] == route
        }
        for case in cases:
            for target in sorted(targets):
                if route == "reference" and case.lang != target:
                    continue
                for config in configs:
                    if (case.id, target, config) not in measured:
                        raise ValueError(
                            f"Missing {route} result for {case.id} on {target} {config}"
                        )


def fuzz(folder: Path, importers) -> None:
    """Each input in a passing campaign must run through every configured route."""
    results = _summary(folder)["importers"]
    for name, importer in importers.items():
        result = results.get(name, {})
        total = result.get("inputs")
        if type(total) is not int or total < 1:
            raise ValueError(f"No fuzz inputs measured for {name}")
        measured = Counter()
        for key, count in result["outcomes"].items():
            _, backend, _ = key.split("|")
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid fuzz count for {name} to {backend}")
            measured[backend] += count
        for backend in importer.backends:
            count = measured[backend]
            if count != total:
                raise ValueError(f"Fuzz ran {count}/{total} for {name} to {backend}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("corpus", "conformance", "fuzz"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--targets", default="")
    args = parser.parse_args(argv)
    targets = set(filter(None, args.targets.split(",")))
    if args.source != "fuzz" and not targets:
        parser.error("Expected the scheduled leg's targets")
    if args.source == "corpus":
        corpus(args.folder, targets)
    elif args.source == "conformance":
        from tests.conformance.cases import CASES

        conformance(args.folder, targets, CASES)
    else:
        from tests.conformance.fuzz.targets import IMPORTERS

        fuzz(args.folder, IMPORTERS)


if __name__ == "__main__":
    main()
