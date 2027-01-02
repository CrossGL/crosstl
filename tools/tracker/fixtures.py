"""Refresh the supported repository fixtures from an existing full conformance report.

An input keeps every previously supported target while its bytes are unchanged. Refreshes are explicit and use
one row per current path. Missing measurements and newly refused outputs cannot lower the baseline.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.conformance import determinism as harness

from .sources import determinism
from .sources.fixture_latency import valid_timings

BASELINE = Path("tests/conformance/fixture-support.jsonl")
MAIN_SEEDS = ["0", "1", "4242"]


def identity(row: dict) -> tuple[str, str]:
    return row["sourceSHA256"], row.get("includesSHA256", "")


def baseline(path: Path) -> dict[str, dict]:
    known = {}
    targets = set(harness.all_backends())
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = row["path"]
        accepted = row["targets"]
        if (
            name in known
            or not determinism.valid_path(name)
            or not re.fullmatch("[0-9a-f]{64}", row["sourceSHA256"])
            or (
                "includesSHA256" in row
                and not re.fullmatch("[0-9a-f]{64}", row["includesSHA256"])
            )
            or not isinstance(accepted, list)
            or not accepted
            or accepted != sorted(set(accepted))
            or not set(accepted) <= targets
        ):
            raise ValueError(f"Invalid support baseline for {name}")
        known[name] = row
    if not known:
        raise ValueError("Invalid support baseline: no supported translations")
    return known


def measured(folder: Path, *, complete: bool = False) -> dict[str, dict]:
    """Stable successes and typed refusals on inputs that still match this checkout."""
    seeds, cases = determinism.read(folder / "determinism.json")
    metadata = json.loads(
        (folder / "translation-times.json").read_text(encoding="utf-8")
    )
    if (
        seeds != MAIN_SEEDS
        or not isinstance(metadata["seeds"], list)
        or not determinism.valid_seeds(metadata["seeds"])
        or sorted(metadata["seeds"], key=int) != seeds
    ):
        if complete:
            raise ValueError("Expected the full set of main-branch hash seeds")
        return {}
    programs = metadata["programs"]
    if not isinstance(programs, dict):
        raise ValueError("Invalid fixture metadata")
    inputs = set(harness.discover_inputs())
    targets = set(harness.all_backends())
    by_path = defaultdict(dict)
    for case in cases:
        if len(case.results) == len(seeds) and len(set(case.results.values())) == 1:
            by_path[case.path][case.backend] = case.results[seeds[0]]
    rows = {}
    for name in sorted(inputs & programs.keys()):
        program = programs[name]
        source = harness.fixture_metadata(harness.REPOSITORY, name)
        if (
            not source
            or source.get("includesSHA256", "") is None
            or identity(program) != identity(source)
            or type(program["bytes"]) is not int
            or program["bytes"] != source["bytes"]
            or not isinstance(program["targets"], dict)
        ):
            continue
        states, outputs = {}, {}
        for target, result in by_path[name].items():
            if " crash " in result:
                if complete:
                    raise ValueError(f"Translation crashed for {name} to {target}")
                continue
            if not valid_timings(program["targets"].get(target), seeds):
                if complete:
                    raise ValueError(f"Missing measurement for {name} to {target}")
                continue
            if result.startswith("ok "):
                states[target] = None
                outputs[target] = result.removeprefix("ok ")
            elif " refused " in result:
                states[target] = result.split()[-1]
        if complete and by_path[name].keys() != targets:
            raise ValueError(f"Incomplete or unstable translations of {name}")
        rows[name] = {**source, "states": states, "outputs": outputs}
    if complete and (not inputs or rows.keys() != inputs):
        missing = ", ".join(sorted(inputs - rows.keys())[:3]) or "no inputs discovered"
        raise ValueError(
            f"Missing inputs or source bytes changed since the measurement: {missing}"
        )
    return rows


def snapshot(rows: dict[str, dict], previous: dict[str, dict]) -> str:
    """Keep all previous successes for unchanged programs, even if a new measurement is a refusal."""
    lines = []
    for name, row in sorted(rows.items()):
        digest, includes = identity(row)
        accepted = {target for target, code in row["states"].items() if code is None}
        old = previous.get(name)
        if old and identity(old) == identity(row):
            accepted.update(old["targets"])
        if accepted:
            lines.append(
                json.dumps(
                    {
                        "path": name,
                        "sourceSHA256": digest,
                        **({"includesSHA256": includes} if includes else {}),
                        "targets": sorted(accepted),
                    }
                )
            )
    return "".join(line + "\n" for line in lines)


def update(folder: Path, path: Path = BASELINE) -> None:
    """Write only after the entire report validates. A failed refresh leaves the existing baseline untouched."""
    old = baseline(path) if path.is_file() else {}
    content = snapshot(measured(folder, complete=True), old)
    if not content:
        raise ValueError("No supported translations in the report")
    with TemporaryDirectory(dir=path.parent) as stage:
        candidate = Path(stage) / path.name
        candidate.write_text(content, encoding="utf-8")
        candidate.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "folder", type=Path, help="the conformance-ci-determinism artifact directory"
    )
    parser.add_argument(
        "--update",
        required=True,
        action="store_true",
        help="refresh the checked-in support baseline",
    )
    update(parser.parse_args().folder)
