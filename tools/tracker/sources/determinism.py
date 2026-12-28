"""Seed-dependent translations and repeatable crashes on the repository's own programs."""

from __future__ import annotations

import json
import re
import shlex
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tests.conformance import determinism as harness

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

_LANGUAGES = {"cgl": "crossgl", "directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
_RESULT = re.compile(
    r"ok [0-9a-f]{64}|error \w+ [0-9a-f]{64} (?:refused [\w.-]+|"
    r"(?:rejected|crash) (?:<external>|crosstl/[\w./-]+\.py:[\w<>]+))"
)


def valid_seeds(seeds: list[str]) -> bool:
    return (
        len(seeds) >= 2
        and all(
            isinstance(seed, str)
            and re.fullmatch(r"0|[1-9][0-9]{0,9}", seed)
            and int(seed) < 2**32
            for seed in seeds
        )
        and len(seeds) == len(set(seeds))
    )


def valid_path(path: str) -> bool:
    return bool(
        re.fullmatch(r"[\w./ +-]{1,512}", path)
        and not path.startswith(("/", "-"))
        and ".." not in PurePosixPath(path).parts
    )


def language(route: str) -> str:
    return _LANGUAGES.get(route, route)


def source_language(path: str) -> str:
    """Use the same public language names as the tracker, including the explicitly named WebGL fixtures."""
    from crosstl.translator.source_registry import SOURCE_REGISTRY

    if path.lower().endswith((".webgl.vert", ".webgl.frag", ".webgl.glsl")):
        return "webgl"
    spec = SOURCE_REGISTRY.get_by_extension(path)
    if not spec:
        raise ValueError(f"Unknown fixture language for {path}")
    return language(spec.name)


@dataclass(frozen=True)
class Case:
    path: str
    backend: str
    results: dict[str, str]

    def problem(self) -> tuple[str, ...]:
        """A crash in an importer can stop every output. Group it once, at the function that raised it."""
        results = self.results.values()
        first = next(iter(results))
        if len(set(results)) > 1:
            if all(r.startswith("ok ") for r in results):
                return "output", self.backend
            if all(r.startswith("error ") and " crash " not in r for r in results):
                return "diagnostic", self.backend
            return "outcome", self.backend
        if first.startswith("error "):
            _, exception, _, kind, site = first.split()
            if kind == "crash":
                return "crash", exception, site
        return ()


def _finding(
    problem: tuple[str, ...], cases: list[Case], seeds: list[str], repository: str
) -> Finding:
    first = cases[0]
    kind = problem[0]
    targets = sorted({language(c.backend) for c in cases})
    frontend = first.backend == "cgl" or (
        kind == "crash" and problem[2].startswith("crosstl/backend/")
    )
    if frontend:
        targets = sorted({source_language(c.path) for c in cases} | {"crossgl"})
    if kind == "crash":
        _, exception, site = problem
        key = make_key("determinism", "crash", text.digest(exception, site))
        title = f"CrossTL repeatedly raises {exception} in {site}"
        reason = (
            f"Multiple hash seeds trigger {text.code(exception)} at {text.code(site)}."
        )
        command = f"PYTHONHASHSEED={next(iter(first.results))} python -m crosstl translate {shlex.quote(first.path)} --backend {first.backend} --output -"
    else:
        name = "CrossGL" if first.backend == "cgl" else text.name(targets[0])
        key = make_key("determinism", kind, first.backend)
        change = {
            "output": "output",
            "diagnostic": "diagnostic",
            "outcome": "translation outcome",
        }[kind]
        title = f"{name} {change} depends on PYTHONHASHSEED"
        reason = "The same source and target give different results when only Python's hash seed changes."
        command = f"python -m tests.conformance.determinism --seeds {','.join(seeds)} --backends {first.backend} -- {shlex.quote(first.path)}"
    # Keep the measured seed set with each cell. A narrower rerun cannot clear a broader one.
    marker = items_marker(text.digest(*seeds, c.path, c.backend) for c in cases)
    if len(marker) > 20_000:
        marker = items_marker(text.digest(*seeds, c.backend) for c in cases)
    return Finding(
        key,
        text.short(title),
        text.body(
            [MARKER.format(key), marker],
            [
                [
                    reason,
                    "",
                    f"The check found {text.count(len(cases), 'affected translation')}. "
                    "These are the results for the first example, including SHA-256 hashes of outputs or error messages.",
                    "",
                    text.fence(
                        "\n".join(
                            f"seed {seed}: {value}"
                            for seed, value in first.results.items()
                        )
                    ),
                ],
                ["### Reproduce", "", "```bash", command, "```"],
                [
                    "### Affected translations",
                    "",
                    *text.bullets(
                        (
                            f"{text.code(c.path)} to {text.code(c.backend)}"
                            for c in cases
                        ),
                        20,
                    ),
                ],
                [
                    "### Done when",
                    "",
                    "Each input translates identically or returns the same typed diagnostic under every seed. Add a regression test for the affected translation.",
                ],
            ],
            repository,
            "the affected translations have been checked again without this failure",
        ),
        (
            LABEL,
            "bug",
            "conformance",
            *(text.backend_label(target) for target in targets),
            "area:frontend" if frontend else "area:codegen",
            "priority:medium" if kind == "diagnostic" else "priority:high",
            "effort:medium",
            "help wanted",
        ),
        parent="epic/quality",
        milestone="Production ready",
        weight=len(cases),
        direct_evidence=kind != "diagnostic"
        and any(
            all(not result.endswith(" <external>") for result in case.results.values())
            for case in cases
        ),
    )


def read(report: Path) -> tuple[list[str], list[Case]]:
    """Validate each seed's observations before using the report for any comparison."""
    data = json.loads(report.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not valid_seeds(list(data))
        or not all(isinstance(batch, dict) for batch in data.values())
    ):
        raise ValueError(
            "Expected results for at least two distinct numeric hash seeds"
        )
    seeds = sorted(data, key=int)
    targets = set(harness.all_backends())
    cases = []
    for cell in sorted(set().union(*data.values())):
        path, backend = cell.split("\t")
        results = {seed: data[seed][cell] for seed in seeds if cell in data[seed]}
        if (
            backend not in targets
            or not valid_path(path)
            or not all(
                isinstance(value, str) and _RESULT.fullmatch(value)
                for value in results.values()
            )
        ):
            raise ValueError(f"Invalid determinism result for {cell}")
        cases.append(Case(path, backend, results))
    return seeds, cases


def scan(report: Path, repository: str, commit: str = "") -> list[Scan]:
    """Two seeds can demonstrate a difference. Only a full comparison can settle an earlier failure."""
    seeds, cases = read(report)
    groups: dict[tuple[str, ...], list[Case]] = defaultdict(list)
    measured: dict[str, set[str]] = defaultdict(set)
    observed = set()
    for case in cases:
        if len(case.results) < 2:
            continue
        if len(case.results) == len(seeds):
            measured[case.backend].add(case.path)
            observed.add(text.digest(*seeds, case.path, case.backend))
        if problem := case.problem():
            groups[problem].append(case)
    if not observed and not groups:
        raise ValueError("No complete translations or reproducible failures")
    # Large issues use one marker per target. They require the entire target inventory to run again.
    inventory = set(harness.discover_inputs())
    for backend, paths in measured.items():
        if inventory and inventory <= paths:
            observed.add(text.digest(*seeds, backend))
    return [
        Scan(
            "determinism",
            [
                _finding(problem, cases, seeds, repository)
                for problem, cases in sorted(groups.items())
            ],
            ("determinism/",),
            "The affected translations ran under the same hash seeds again without this failure.",
            commit=commit,
            observed=frozenset(observed),
        )
    ]
