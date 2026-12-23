"""Refusals in the coverage rows and gaps in the translation matrix.

The coverage workflow files one issue for each cause of wrong results in a row and lists refusals on the tracking
issues only (:mod:`tools.coverage.issues`). Here every refusal of a row belongs to one issue as well, keyed by the
feature family and the diagnostic's code: the functions of one library type that one check refuses are one task.

A gap of the matrix is taken only when neither the source's input row nor the target's output row has it, since a fix
there closes it too. The rest are grouped by target and cause. A cause with one gap has no issue of its own unless
its output is wrong; the tracking issue of the target lists it.

A language construct whose translation runs beside the target's own probe (:func:`tools.coverage.execution.stands_in`)
and computes something else says nothing about the cause, and an importer that misreads it is wrong into every target.
So each construct of a source language is one issue, whatever the targets.
"""

from __future__ import annotations

import re
import shlex
from collections import defaultdict

from tools.coverage import (
    causes,
    decorations,
    execution,
    ir,
    issues,
    linking,
    pairs,
    placeholders,
    publish,
    runner,
)

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

ROWS = "Every feature"
MATRIX = "Every language pair"
RESULTS = "Same results"
FIXED = "No coverage probe fails this way any more, so the issue is closed."
_GAPS = ("refused", "wrong")
# The refusal of a whole stage says that the target has no such programs, which no change to CrossTL can lift.
_NO_STAGE = re.compile(r"-stage-unsupported\b")
_LIBRARY = re.compile(r"[\w-]+")
# Features that need more than a mapping from one spelling to another.
_LARGE_FAMILIES = {"RayQuery", "enqueue-kernels", "pipe", "graphics"}
_MISSING_NAMES = {
    "undeclared-function": "function",
    "undeclared-identifier": "built-in value",
    "undeclared-type": "type",
}


def family(feature: dict) -> str:
    """The library group of a feature, or its category when the group only describes the probe's instructions."""
    group = feature.get("group") or ""
    if _LIBRARY.fullmatch(group) and not group.startswith("Op"):
        return group
    return feature["category"]


def _rows(report: dict) -> list[dict]:
    return [
        row
        for row in report["backends"]
        if row.get("offered")
        and row.get("score") is not None
        and row["language"] != ir.LANGUAGE
    ]


def _refusal_effort(features: list[dict], kind: str, group: str) -> str:
    if group in _LARGE_FAMILIES or len(features) > 40:
        return "large"
    if len(features) <= 3 and kind in _MISSING_NAMES:
        return "small"
    return "medium"


def _refusal_priority(features: list[dict], row: dict) -> str:
    # The rows furthest from complete are where one issue moves the score most.
    if len(features) >= 20:
        return "high"
    return "medium" if len(features) >= 4 or row["score"] >= 90 else "low"


def _refusal_title(
    row: dict, group: str, kind: str, features: list[dict], alone: bool
) -> str:
    name = f"{text.name(row['language'])} {row['direction']}"
    if len(features) == 1:
        return text.short(f"{name}: support `{features[0]['name']}`")
    if kind in _MISSING_NAMES:
        return text.short(f"{name}: add the missing `{group}` {_MISSING_NAMES[kind]}s")
    suffix = "" if alone else f" ({kind})"
    return text.short(f"{name}: support the refused `{group}` features{suffix}")


def _refusal(
    row: dict,
    group: str,
    kind: str,
    features: list[dict],
    alone: bool,
    repository: str,
) -> Finding:
    language, direction = row["language"], row["direction"]
    first = features[0]
    by_cause: dict[str, list[dict]] = defaultdict(list)
    for feature in features:
        by_cause[causes.cause(feature, language)].append(feature)
    lines = []
    for _, members in sorted(by_cause.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shown = ", ".join(text.code(f["name"]) for f in members[: text.LISTED])
        more = (
            f" and {len(members) - text.LISTED} more"
            if len(members) > text.LISTED
            else ""
        )
        said = text.code(text.short(text.message(members[0].get("detail", "")), 300))
        lines.append(f"{shown}{more}: {said}")
    what = (
        f"imports its generated {text.name(language)} probe, which the reference tool accepts"
        if direction == "input"
        else "translates its generated CrossGL probe"
    )
    affected = (
        f"{text.count(len(features), 'feature')} of the {text.name(language)} {direction} row"
        f" {'is' if len(features) == 1 else 'are'} refused with a typed diagnostic when CrossTL {what}."
    )
    effort = _refusal_effort(features, kind, group)
    invited = ["help wanted"] if effort != "large" else []
    if effort == "small":
        invited.append("good first issue")
    where = (
        text.paths(importers=[language])
        if direction == "input"
        else text.paths(generators=[language])
    )
    done = "every feature listed here is supported"
    key = make_key("refusal", language, direction, group, kind)
    return Finding(
        key,
        _refusal_title(row, group, kind, features, alone),
        text.body(
            [
                MARKER.format(key),
                items_marker(f"{language}/{direction}/{f['name']}" for f in features),
            ],
            [
                [affected],
                ["### What fails", "", *text.bullets(lines)],
                [
                    "### Reproduce",
                    "",
                    "```bash",
                    f"python -m tools.coverage run --backend {language} --direction {direction}"
                    f" --feature {shlex.quote(first['name'])} --keep probes",
                    "```",
                    "",
                    f"`probes/{issues.kept_folder(language, direction, first['name'])}/` then holds the probe and,"
                    " if there is one, its translation.",
                ],
                [
                    "### Where to look",
                    "",
                    *where,
                    "- The CrossGL language itself: `crosstl/translator`",
                ],
                [
                    "### Done when",
                    "",
                    "The command above reports each feature as supported and a test next to the existing ones covers it."
                    " A part of the list is a fine pull request; the issue shrinks as features pass.",
                ],
            ],
            repository,
            done,
        ),
        (
            LABEL,
            "enhancement",
            text.backend_label(language),
            f"direction:{direction}",
            issues.AREA[direction],
            f"priority:{_refusal_priority(features, row)}",
            f"effort:{effort}",
            *invited,
        ),
        parent=issues.tracking_key(row),
        milestone=ROWS,
        weight=len(features),
    )


def rows(report: dict, repository: str) -> Scan:
    """One finding for each family and diagnostic code of each row's refusals."""
    findings = []
    measured = _rows(report)
    unmeasured = set()
    for row in measured:
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for feature in sorted(row["features"], key=lambda f: f["name"]):
            if feature["outcome"] == "refused":
                kind = text.refusal_code(feature.get("detail", "")) or "no-spelling"
                groups[(family(feature), kind)].append(feature)
            elif feature["outcome"] == "untested":
                unmeasured.add(
                    f"{row['language']}/{row['direction']}/{feature['name']}"
                )
        families = [group for group, _ in groups]
        for (group, kind), features in sorted(groups.items()):
            findings.append(
                _refusal(
                    row,
                    group,
                    kind,
                    features,
                    families.count(group) == 1,
                    repository,
                )
            )
    return Scan(
        "coverage rows",
        findings,
        tuple(
            f"{make_key('refusal', row['language'], row['direction'])}/"
            for row in measured
        ),
        FIXED,
        frozenset(unmeasured),
        report.get("commit") or "",
    )


def own_gaps(report: dict) -> list[tuple[dict, dict]]:
    """The ``(cell, feature)`` gaps of the matrix that no row has and the target's stages allow."""
    keyed = pairs.keys(report["backends"])
    sources: dict[str, set] = defaultdict(set)
    targets: dict[str, set] = defaultdict(set)
    for row in report["backends"]:
        for feature in row.get("features") or []:
            if feature["outcome"] not in _GAPS:
                continue
            name = (feature["category"], feature["name"])
            if row["direction"] == "input":
                sources[row["language"]].add(name)
            elif row["direction"] == "output":
                targets[row["language"]].add(keyed.get((row["language"], *name)))
    found = []
    for cell in report.get("pairs", []):
        for feature in cell.get("features") or []:
            if feature["outcome"] not in _GAPS:
                continue
            name = (feature["category"], feature["name"])
            if name in sources[cell["source"]]:
                continue
            if keyed.get((cell["source"], *name)) in targets[cell["target"]]:
                continue
            if _NO_STAGE.search(text.refusal_code(feature.get("detail", ""))):
                continue
            found.append((cell, feature))
    return found


def _silent(feature: dict) -> bool:
    """Whether the reference tool accepts the wrong output of ``feature``, and only running or reading it shows."""
    detail = feature.get("detail") or ""
    return bool(
        execution.found(detail)
        or linking.found(detail)
        or decorations.LOSES in detail
        or placeholders.PLACEHOLDER in detail
    )


def _computes_otherwise(feature: dict) -> bool:
    """Whether ``feature`` is a construct whose translation computes something else than the target's own probe."""
    detail = feature.get("detail") or ""
    return execution.DIVERGED in detail and execution.STAND_IN in detail


def _construct(
    source: str, name: str, gaps: list[tuple[dict, dict]], repository: str
) -> Finding:
    """The issue for the construct ``name`` of ``source``, which computes something else in the targets of ``gaps``."""
    key = make_key("construct", source, name)
    targets = [cell["target"] for cell, _ in gaps]
    cell, first = gaps[0]
    target = cell["target"]
    names = text.names(text.name(t) for t in targets)
    folder = issues.kept_folder(source, "input", name)
    return Finding(
        key,
        text.short(
            f"{text.name(source)} `{name}` computes something else in {names} output"
        ),
        text.body(
            [
                MARKER.format(key),
                items_marker(f"{source}/{c['target']}/{name}" for c, _ in gaps),
            ],
            [
                [
                    f"CrossTL translates the {text.name(source)} probe of `{name}` to {names} without a diagnostic, and"
                    " the reference tool accepts the output. Run on the same inputs, it does not compute what the"
                    " target's own probe of the construct computes. The probes of a construct compute the same results in"
                    " every language, so the translation changes the program.",
                ],
                [text.fence(first["detail"])],
                [
                    "### Reproduce",
                    "",
                    f"To write the {text.name(source)} probe and translate it, which needs no reference tool:",
                    "",
                    "```bash",
                    f"python -m tools.coverage run --backend {source} --direction input"
                    f" --feature {shlex.quote(name)} --keep probes",
                    f"python -m crosstl translate probes/{folder}/probe.*"
                    f" --source-backend {runner.INPUT_BACKENDS[source]}"
                    f" --backend {runner.OUTPUT_BACKENDS[target]} --output -",
                    "```",
                    "",
                    "Compare the output with the probe by reading: a changed operator, a lost reference parameter, a"
                    " narrower type or a member at another offset are the usual causes.",
                ],
                [
                    "### Where to look",
                    "",
                    *text.paths(
                        importers=[source],
                        generators=targets if len(targets) == 1 else (),
                    ),
                ],
                [
                    "### Done when",
                    "",
                    f"The translation computes what the {text.name(source)} source does, or raises a typed diagnostic,"
                    " with a test for the construct.",
                ],
            ],
            repository,
            "each target computes the same result",
        ),
        (
            LABEL,
            "bug",
            text.backend_label(source),
            "direction:input",
            "area:frontend",
            "priority:high",
            "effort:medium",
            "help wanted",
        ),
        milestone=RESULTS,
        weight=len(gaps),
    )


def matrix_key(target: str) -> str:
    return make_key("matrix", target)


def _cell_name(source: str, target: str) -> str:
    return f"{text.name(source)} to {text.name(target)}"


def _matrix_cause(
    target: str,
    outcome: str,
    cause: str,
    gaps: list[tuple[dict, dict]],
    repository: str,
) -> Finding:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for cell, feature in gaps:
        by_source[cell["source"]].append(feature)
    sources = sorted(by_source, key=text.name)
    source = sources[0]
    first = by_source[source][0]
    wrong = outcome == "wrong"
    said = text.message(first.get("detail", "")) or "no diagnostic was recorded"
    listed = [
        f"{_cell_name(name, target)}: "
        + ", ".join(text.code(f["name"]) for f in by_source[name][: text.LISTED])
        + (
            f" and {len(by_source[name]) - text.LISTED} more"
            if len(by_source[name]) > text.LISTED
            else ""
        )
        for name in sources
    ]
    verdict = (
        f"CrossTL writes {text.name(target)} that the reference tool rejects or that does not do what the source does,"
        " without raising a diagnostic"
        if wrong
        else f"CrossTL refuses to write {text.name(target)}, with this diagnostic"
    )
    key = make_key("matrix", target, text.digest(outcome, cause))
    many = len(sources) > 3
    origin = (
        f"{len(sources)} languages"
        if many
        else text.names(text.name(s) for s in sources)
    )
    effort = "medium" if len(gaps) < 40 else "large"
    # Output that the reference tool rejects is caught at the user's next build; output it accepts is not caught.
    silent = any(map(_silent, (feature for _, feature in gaps)))
    if silent or len(gaps) >= (5 if wrong else 20):
        priority = "high"
    else:
        priority = "medium" if wrong or len(gaps) >= 4 else "low"
    return Finding(
        key,
        text.short(f"{origin} to {text.name(target)}: {said}"),
        text.body(
            [
                MARKER.format(key),
                items_marker(f"{c['source']}/{target}/{f['name']}" for c, f in gaps),
            ],
            [
                [
                    f"{text.count(len(gaps), 'feature')} of the translation matrix"
                    f" {'fails' if len(gaps) == 1 else 'fail'} for one reason. Each language works on its own:"
                    f" the source's input and the {text.name(target)} output pass their probes. Translated from one to"
                    f" the other, {verdict}:",
                ],
                [text.fence(first.get("detail") or said)],
                ["### Affected features", "", *text.bullets(listed)],
                [
                    "### Reproduce",
                    "",
                    "The cell's page lists every gap:"
                    f" [{_cell_name(source, target)}](https://github.com/{repository}/blob/coverage/"
                    f"{publish.page(by_cell(gaps, source))}). To write the {text.name(source)} probe of the first one"
                    " and translate it, which needs no reference tool:",
                    "",
                    "```bash",
                    f"python -m tools.coverage run --backend {source} --direction input"
                    f" --feature {shlex.quote(first['name'])} --keep probes",
                    f"python -m crosstl translate probes/{issues.kept_folder(source, 'input', first['name'])}/probe.*"
                    f" --source-backend {runner.INPUT_BACKENDS[source]}"
                    f" --backend {runner.OUTPUT_BACKENDS[target]} --output -",
                    "```",
                ],
                [
                    "### Where to look",
                    "",
                    *text.paths(importers=sources[:4], generators=[target]),
                ],
                [
                    "### Done when",
                    "",
                    f"Each listed probe translates to {text.name(target)} that the reference tool accepts and that"
                    " computes the same result, with a test for the construct.",
                ],
            ],
            repository,
            "no cell fails this way",
        ),
        (
            LABEL,
            "bug" if wrong else "enhancement",
            text.backend_label(target),
            "area:codegen",
            f"priority:{priority}",
            f"effort:{effort}",
            *(("help wanted",) if effort != "large" else ()),
        ),
        parent=matrix_key(target),
        milestone=MATRIX,
        weight=len(gaps),
        file=wrong or len(gaps) > 1,
    )


def by_cell(gaps: list[tuple[dict, dict]], source: str) -> dict:
    return next(cell for cell, _ in gaps if cell["source"] == source)


def _matrix_tracking(
    target: str,
    cells: list[dict],
    small: list[tuple[dict, dict]],
    repository: str,
) -> Finding:
    key = matrix_key(target)
    table = ["| From | Score | Gaps |", "| --- | --- | --- |"]
    gaps = 0
    for cell in sorted(cells, key=lambda c: text.name(c["source"])):
        count = cell["counts"]["refused"] + cell["counts"]["wrong"]
        gaps += count
        page = f"https://github.com/{repository}/blob/coverage/{publish.page(cell)}"
        table.append(
            f"| [{text.name(cell['source'])}]({page}) | {cell['score']:.1f} % | {count} |"
        )
    listed = [
        f"{text.name(cell['source'])} `{feature['name']}`: "
        + text.code(text.short(text.message(feature.get("detail", "")), 200))
        for cell, feature in small
    ]
    sections = [
        [
            f"How completely CrossTL translates each source language straight to {text.name(target)}. The coverage"
            " workflow measures the matrix nightly. A gap that the source's input row or the"
            f" {text.name(target)} output row also has is tracked there. Every other cause that several features"
            " share, or that gives wrong output, is a sub-issue of this one.",
        ],
        table,
    ]
    if listed:
        sections.append(
            [
                "### Single gaps",
                "",
                "Each of these is one feature with a cause of its own, so it has no issue. They make good small pull"
                " requests: say in a comment here which one you are working on.",
                "",
                *text.bullets(listed, 150),
            ]
        )
    return Finding(
        key,
        f"Every language to {text.name(target)}: {text.count(gaps, 'gap')}",
        text.body(
            [MARKER.format(key)],
            sections,
            repository,
            f"every measured feature reaches {text.name(target)}",
        ),
        (
            LABEL,
            "enhancement",
            text.backend_label(target),
            "direction:output",
            "area:codegen",
        ),
        milestone=MATRIX,
        weight=gaps,
        structural=True,
    )


def matrix(report: dict, repository: str) -> Scan:
    """One finding for each target and cause of the matrix's own gaps, and one that tracks each target."""
    cells = [cell for cell in report.get("pairs", []) if cell.get("score") is not None]
    if not cells:
        return Scan("translation matrix", [])
    groups: dict[tuple[str, str, str], list] = defaultdict(list)
    constructs: dict[tuple[str, str], list] = defaultdict(list)
    for cell, feature in own_gaps(report):
        if _computes_otherwise(feature):
            constructs[(cell["source"], feature["name"])].append((cell, feature))
            continue
        cause = causes.cause(feature, cell["source"])
        groups[(cell["target"], feature["outcome"], cause)].append((cell, feature))
    findings = [
        _construct(source, name, gaps, repository)
        for (source, name), gaps in sorted(constructs.items())
    ]
    small: dict[str, list] = defaultdict(list)
    for (target, outcome, cause), gaps in sorted(groups.items()):
        finding = _matrix_cause(target, outcome, cause, gaps, repository)
        findings.append(finding)
        if not finding.file:
            small[target] += gaps
    by_target: dict[str, list[dict]] = defaultdict(list)
    for cell in cells:
        by_target[cell["target"]].append(cell)
    for target, found in sorted(by_target.items()):
        if any(c["counts"]["refused"] + c["counts"]["wrong"] for c in found):
            findings.append(_matrix_tracking(target, found, small[target], repository))
    unmeasured = frozenset(
        f"{cell['source']}/{cell['target']}/{feature['name']}"
        for cell in cells
        for feature in cell["features"]
        if feature["outcome"] == "untested"
    )
    measured = tuple(matrix_key(target) for target in sorted(by_target))
    # A matrix measured without a runtime shows nothing about what its translations compute.
    ran = {
        f"{make_key('construct', cell['source'])}/"
        for cell in cells
        if cell.get("executed") and execution.stands_in(cell["source"], cell["target"])
    }
    stamp = report.get("matrix") or {}
    return Scan(
        "translation matrix",
        findings,
        tuple(f"{key}/" for key in measured) + measured + tuple(sorted(ran)),
        "No cell of the translation matrix fails this way any more, so the issue is closed.",
        unmeasured,
        stamp.get("commit") or report.get("commit") or "",
    )


def scan(report: dict, repository: str) -> list[Scan]:
    return [rows(report, repository), matrix(report, repository)]
