"""Translations of repository programs that cost significant CPU time under every tested hash seed."""

from __future__ import annotations

import json
import shlex
from collections import defaultdict
from pathlib import Path

from tests.conformance import determinism as harness

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key
from .corpus import SLOW_SECONDS, SPEED
from .determinism import language, valid_path, valid_seeds


def _source(path: str) -> str:
    from crosstl.translator.source_registry import SOURCE_REGISTRY

    spec = SOURCE_REGISTRY.get_by_extension(path)
    if not spec:
        raise ValueError(f"Unknown fixture language for {path}")
    return language(spec.name)


def _route(seeds: list[str], source: str, target: str) -> str:
    return text.digest(*seeds, source, target)


def _finding(
    source: str,
    programs: dict[str, dict[str, int]],
    sizes: dict[str, int],
    seeds: list[str],
    repository: str,
) -> Finding:
    key = make_key("fixture-latency", source)
    markers = items_marker(
        text.digest(*seeds, path, target)
        for path in programs
        for target in programs[path]
    )
    if len(markers) > 20_000:
        markers = items_marker(
            _route(seeds, source, target)
            for paths in programs.values()
            for target in paths
        )
    ordered = sorted(programs, key=lambda p: (-max(programs[p].values()), p))
    first = ordered[0]
    backends = sorted(programs[first])
    count = sum(map(len, programs.values()))
    lines = []
    for path in ordered[:20]:
        targets = ", ".join(
            f"{text.code(target)} ≥{seconds} s"
            for target, seconds in sorted(programs[path].items())
        )
        lines.append(f"- {text.code(path)} ({sizes[path]:,} bytes) — {targets}")
    if len(ordered) > 20:
        lines.append(
            f"- See `translation-times.json` for {len(ordered) - 20} further programs."
        )
    label = "CrossGL" if source == "crossgl" else text.name(source)
    return Finding(
        key,
        f"{label} repository shaders take at least {SLOW_SECONDS} CPU seconds to translate",
        text.body(
            [MARKER.format(key), markers],
            [
                [
                    f"The check found {text.count(count, 'translation')} that took at least {SLOW_SECONDS} seconds of translator CPU time "
                    "under every tested hash seed. This includes time spent diagnosing unsupported inputs. "
                    "Time waiting for a runner or an external formatter is excluded.",
                ],
                ["### Programs", "", *lines],
                [
                    "### Reproduce",
                    "",
                    "```bash",
                    f"python -m tests.conformance.determinism --seeds {','.join(seeds)} --backends {','.join(backends)} "
                    f"--timings translation-times.json -- {shlex.quote(first)}",
                    "```",
                    "",
                    "The file records the input size in bytes and CPU milliseconds for each seed, in command-line order.",
                ],
                [
                    "### Done when",
                    "",
                    f"Every affected route takes less than {SLOW_SECONDS} CPU seconds under all tested seeds "
                    "and still produces the same shader or typed diagnostic.",
                ],
            ],
            repository,
            "each affected translation is below the time limit under every seed",
        ),
        (
            LABEL,
            "conformance",
            "performance",
            text.backend_label(source),
            "priority:high" if count >= 5 else "priority:medium",
            "effort:large",
        ),
        parent="epic/performance",
        milestone=SPEED,
        weight=count,
    )


def scan(report: Path, repository: str, commit: str = "") -> list[Scan]:
    data = json.loads(report.read_text(encoding="utf-8"))
    seeds, programs = data["seeds"], data["programs"]
    if (
        not isinstance(seeds, list)
        or not valid_seeds(seeds)
        or not isinstance(programs, dict)
    ):
        raise ValueError("Invalid fixture timing report")
    seeds = sorted(seeds, key=int)
    targets = set(harness.all_backends())
    # Discovery initializes the same source registry the translator uses.
    inputs = harness.discover_inputs()
    measured = defaultdict(set)
    slow = defaultdict(lambda: defaultdict(dict))
    sizes = {}
    observed = set()
    for path, program in programs.items():
        size = program["bytes"]
        if (
            not valid_path(path)
            or type(size) is not int
            or size < 0
            or not isinstance(program["targets"], dict)
            or not program["targets"]
        ):
            raise ValueError(f"Invalid fixture measurement for {path}")
        sizes[path] = size
        source = _source(path)
        for target, times in program["targets"].items():
            if (
                target not in targets
                or not isinstance(times, list)
                or len(times) != len(seeds)
                or not all(type(t) is int and t >= 0 for t in times)
            ):
                raise ValueError(f"Invalid fixture timing for {path} to {target}")
            # A noisy result is insufficient both to file a new issue and to close an earlier one.
            if min(times) >= 1000 * SLOW_SECONDS:
                slow[source][path][target] = max(
                    t
                    for t in (SLOW_SECONDS, 30, 60, 120, 300)
                    if min(times) >= t * 1000
                )
            elif max(times) >= 1000 * SLOW_SECONDS:
                continue
            observed.add(text.digest(*seeds, path, target))
            measured[(source, target)].add(path)
    if not programs:
        raise ValueError("No complete fixture timings")
    # If a large issue omits individual examples, require the complete input language for that target.
    inventory = defaultdict(set)
    for path in inputs:
        inventory[_source(path)].add(path)
    for (source, target), paths in measured.items():
        if inventory[source] and inventory[source] <= paths:
            observed.add(_route(seeds, source, target))
    return [
        Scan(
            "fixture-latency",
            [
                _finding(source, group, sizes, seeds, repository)
                for source, group in sorted(slow.items())
            ],
            ("fixture-latency/",),
            "All affected translations completed below the CPU time limit under every tested seed.",
            commit=commit,
            observed=frozenset(observed),
        )
    ]
