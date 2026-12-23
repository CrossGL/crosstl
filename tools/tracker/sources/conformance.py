"""Conformance cases whose translation computes something else (``tests/conformance``).

The committed scoreboards record the best result each case has reached on each runtime, so a cell that is neither
preserved nor refused there is a known wrong result that the conformance gate lets through. One finding per case.
A typed refusal is a right answer here: some targets cannot express the case.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

MILESTONE = "Same results"
SCOREBOARDS = Path("tests/conformance/scoreboards")
CASES = Path("tests/conformance/cases")
_FINE = {"preserved", "observed", "compiled-only", "refused"}
_MEANING = {
    "diverged": "runs and computes different values",
    "driver-rejected": "passes the checker, but the driver rejects it",
    "interface-changed": "no longer binds the buffers or constants the source binds",
    "invalid": "is rejected by the target's checker",
    "memory-corruption": "writes outside its output buffer",
    "runtime-error": "fails when it runs",
    "timeout": "does not finish",
    "translator-error": "is not produced: CrossTL fails without a typed diagnostic",
}
_SERIOUS = {"memory-corruption", "invalid", "translator-error"}
_LANGUAGES = {"cgl": "crossgl"}


def read(paths: Iterable[Path]) -> dict[str, str]:
    """The outcome of every cell of the scoreboards CI checks against."""
    cells = {}
    for path in paths:
        board = json.loads(path.read_text(encoding="utf-8"))
        cells |= {
            identity: cell["outcome"] for identity, cell in board["cells"].items()
        }
    return cells


def scan(cells: dict[str, str], repository: str) -> list[Scan]:
    found: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(set))
    for identity, outcome in cells.items():
        case, language, target, config, route, _, runtime = identity.split("|")
        # The reference route runs the source on its own compiler, which CrossTL has no part in.
        if outcome not in _FINE and route == "translated":
            found[(case, language)][(target, outcome)].add((runtime, config))
    findings = []
    for (case, language), results in sorted(found.items()):
        language = _LANGUAGES.get(language, language)
        targets = sorted({target for target, _ in results})
        rows = [
            "| Target | Result | Runtime | Compiler settings |",
            "| --- | --- | --- | --- |",
        ]
        for (target, outcome), runs in sorted(results.items()):
            runtimes = ", ".join(sorted({runtime for runtime, _ in runs}))
            configs = ", ".join(sorted({config for _, config in runs}))
            meaning = _MEANING.get(outcome, outcome)
            rows.append(f"| {text.name(target)} | {meaning} | {runtimes} | {configs} |")
        outcomes = {outcome for _, outcome in results}
        key = make_key("conformance", case)
        findings.append(
            Finding(
                key,
                text.short(
                    f"{text.name(language)} case `{case}` changes meaning in {text.names(text.name(t) for t in targets)}"
                ),
                text.body(
                    [MARKER.format(key), items_marker([case])],
                    [
                        [
                            f"The conformance case `{case}` translates from {text.name(language)}, but the result is"
                            " not equivalent to the source:",
                        ],
                        rows,
                        [
                            "### Reproduce",
                            "",
                            "```bash",
                            f"python -m tests.conformance.runner --cases {case} --targets {','.join(targets)}"
                            " --configs strict,relaxed --output conformance-out",
                            "```",
                            "",
                            f"The source is in `{CASES}/{case}/`. The run uses whichever of the runtimes above the"
                            " machine has and leaves the translation in `conformance-out`.",
                        ],
                        [
                            "### Where to look",
                            "",
                            *text.paths(
                                importers=(
                                    [language] if language in text.IMPORTERS else ()
                                ),
                                generators=targets,
                            ),
                            "- The source rule and expected values: `tests/conformance/cases.py`",
                        ],
                        [
                            "### Done when",
                            "",
                            "Each result above is preserved, or refused with a typed diagnostic where the target cannot"
                            " guarantee it, and the scoreboards in `tests/conformance/scoreboards` record it. Where the"
                            " difference is a driver's own bug, say so here and a maintainer will add `limitation`.",
                        ],
                    ],
                    repository,
                    "the committed scoreboards record every result as preserved or refused",
                ),
                (
                    LABEL,
                    "bug",
                    "conformance",
                    *(text.backend_label(t) for t in targets),
                    "area:codegen",
                    f"priority:{'high' if outcomes & _SERIOUS else 'medium'}",
                    "effort:medium",
                    "help wanted",
                ),
                parent="conformance",
                milestone=MILESTONE,
                weight=len(results),
            )
        )
    if findings:
        findings.append(_tracking(len(findings), repository))
    return [
        Scan(
            "conformance",
            findings,
            ("conformance", "conformance/") if cells else (),
            "The committed scoreboards record every result of this case as preserved or refused, so the issue is"
            " closed.",
        )
    ]


def _tracking(cases: int, repository: str) -> Finding:
    return Finding(
        "conformance",
        "Every conformance case keeps its meaning in every target",
        text.body(
            [MARKER.format("conformance")],
            [
                [
                    "The conformance suite runs small programs with known results before and after translation, on"
                    " software and hardware runtimes. The scoreboards in `tests/conformance/scoreboards` record where"
                    " a translation runs but computes something else. Each such case is a sub-issue.",
                ],
                [
                    "```bash",
                    "python -m tests.conformance.runner --output conformance-out",
                    "```",
                ],
            ],
            repository,
            "every case is preserved or refused",
        ),
        (LABEL, "conformance", "bug", "area:codegen"),
        milestone=MILESTONE,
        weight=cases,
        structural=True,
    )
