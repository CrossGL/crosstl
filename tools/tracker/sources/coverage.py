"""Refusals in the coverage rows and gaps in the translation matrix.

The coverage workflow files one issue for each cause of wrong results in a row and lists refusals on the tracking
issues only (:mod:`tools.coverage.issues`). Here every refusal of a row belongs to one issue as well, keyed by the
feature family and the diagnostic's code: the functions of one library type that one check refuses are one task.

Each distinct matrix failure is grouped by target and cause. A row refusal accounts for a refusal in the matrix,
but never for wrong output. The same wrong result is tracked once when both a row and a cell show it.

A language construct whose translation runs beside the target's own probe (:func:`tools.coverage.execution.stands_in`)
and computes something else says nothing about the cause, and an importer that misreads it is wrong into every target.
So each construct of a source language is one issue, whatever the targets.
"""

from __future__ import annotations

import re
import shlex
from collections import defaultdict
from dataclasses import replace

from tools.coverage import (
    causes,
    decorations,
    entries,
    execution,
    ir,
    issues,
    linking,
    pairs,
    placeholders,
    publish,
    report,
    runner,
)
from tools.coverage.report import (
    execution_verdicts,
    including_device_failures,
    timed_out,
)

from .. import text
from ..model import LABEL, MARKER, Finding, Issue, Scan, items_marker, make_key
from . import probes, runtime

ROWS = "Every feature"
MATRIX = "Every language pair"
RESULTS = "Same results"
FIXED = "No coverage probe fails this way any more, so the issue is closed."
_GAPS = ("refused", "wrong")
# A target probe can stand in for the original source. pairs.stand_in chooses the
# reference, including the different numeric widths of CUDA and OpenCL subgroups.
_REFERENCE_BUILDER = ("tools/coverage/pairs.py",)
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
    missing_ir: set[str],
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
    # The IR row is derived from the output probes. One issue should cover both views of the same refusal.
    ir_members = [
        text.code(feature["name"])
        for feature in features
        if direction == "output" and f"{language}/{feature['name']}" in missing_ir
    ]
    if ir_members:
        affected += (
            " The CrossGL IR row has no verified way to express the operations behind "
            + text.names(ir_members[: text.LISTED])
            + ". Check the CrossGL spelling and type rules as well as the target generator."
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
            *((text.backend_label(ir.LANGUAGE),) if ir_members else ()),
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


def _pending_validation(entry: dict, feature: dict) -> bool:
    """An unavailable checker can neither diagnose nor retire a translation bug."""
    return bool(
        timed_out(entry, feature) or probes.missing_derivative_validator(entry, feature)
    )


def _observed(entries: list[dict], left: str, right: str) -> frozenset[str]:
    """A shorter feature inventory cannot establish that a missing operation now works."""
    observed = frozenset(
        f"{row[left]}/{row[right]}/{feature['name']}"
        for row in entries
        for feature in row["features"]
        if feature["outcome"] in ("supported", "refused", "wrong")
        and not _pending_validation(row, feature)
    )
    if right != "target":
        return observed
    return observed | frozenset(
        f"linked/{device}/{cell['source']}/{cell['target']}/{feature['name']}"
        for cell in entries
        for feature, device in report.successful_links(cell)
    )


def rows(report: dict, repository: str) -> Scan:
    """One finding for each family and diagnostic code of each row's refusals."""
    findings = []
    measured = _rows(report)
    missing_ir = {
        member
        for row in report["backends"]
        if row["language"] == ir.LANGUAGE
        for feature in row.get("features", ())
        if feature["outcome"] in _GAPS
        for member in feature.get("members", ())
    }
    unmeasured = set()
    for row in measured:
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for feature in sorted(row["features"], key=lambda f: f["name"]):
            if feature["outcome"] == "refused":
                kind = text.refusal_code(feature.get("detail", "")) or "no-spelling"
                groups[(family(feature), kind)].append(feature)
            elif feature["outcome"] == "untested" or _pending_validation(row, feature):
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
                    missing_ir,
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
        observed=_observed(measured, "language", "direction"),
    )


_FIRST_WORD = re.compile(
    r"([1-9][0-9]*) output words differ\. The first, word (0|[1-9][0-9]*), is "
    r"(0x[0-9a-f]{8}); (the native probe writes|the exact checked result is) (0x[0-9a-f]{8})\."
)


_DEPTH_OUTPUT = re.compile(
    r"Vulkan depth comparison ([a-z]+) to ([a-z]+) ([a-z-]+) "
    r"\(reference ([a-f0-9]{64}), result ([a-f0-9]{64})\)\."
)


def _depth_output(entry, feature, line, count, index, expected, header):
    """Only a matching native draw can prove a second result behind the same first wrong word."""
    proof = _DEPTH_OUTPUT.fullmatch(line)
    if not proof or len(count) > 2 or len(index) != 2:
        return None
    source, target, name, reference, result = proof.groups()
    draws = execution.vulkan_draws
    if (
        source != entry.get("source", entry.get("language"))
        or target != entry.get("target", entry.get("language"))
        or source not in draws.LANGUAGES
        or name != feature.get("name")
        or not all(draws.depth_profile(language, name) for language in (source, target))
        or feature.get("category") != draws.PROBES[name]
        or not 64 <= int(index) <= 80 - int(count)
        or reference == result
    ):
        return None
    if "source" in entry:
        if source == target or not execution.runs_pair(source, target):
            return None
    elif entry.get("direction") != "input":
        return None
    compilers = execution.draw_compilers((source, target), name)
    if (
        header
        != f"on vulkan-lavapipe as SPIR-V from {compilers}, the translation {execution.DIVERGED}"
    ):
        return None
    if draws.depth_word(name, int(index) % 4) != int(expected, 16):
        return None
    return (header, source, reference), result


def _first_word(entry: dict, feature: dict):
    """The compiler, device and first word compared by execution._disagreement, plus the actual value."""
    header, _, body = feature["detail"].partition("\n")
    summary, _, extra = body.partition("\n")
    match = _FIRST_WORD.fullmatch(summary)
    if not match:
        return None
    count, index, actual, reference, expected = match.groups()
    suffix = (
        "'s exact checked result" if reference == "the exact checked result is" else ""
    )
    if actual == expected or not header.endswith(
        f", the translation {execution.DIVERGED}{suffix}"
    ):
        return None
    proof = None
    if not suffix and extra and header.startswith("on vulkan-lavapipe as SPIR-V from "):
        proof = _depth_output(entry, feature, extra, count, index, expected, header)
    return (header, index, expected), actual, proof


def _measured_gaps(entry: dict, features):
    """Attach a readback only for a confirmed failure on its own device."""
    measured = None
    for feature in features:
        if feature["outcome"] not in _GAPS or _pending_validation(entry, feature):
            continue
        detail = feature.get("detail") or ""
        word = None
        if feature.get("runtime") and execution.failure(detail) == execution.DIVERGED:
            if measured is None:
                measured = {
                    (f["category"], f["name"], f["detail"]): _first_word(entry, f)
                    for f, _ in report.execution_failures(entry)
                }
            word = measured.get((feature["category"], feature["name"], detail))
        yield feature, word


def _different_results(row, cell) -> bool:
    """The same cause line can hide two answers. Different inputs or indices alone prove nothing."""
    if row is None or cell is None:
        return False
    if row[0] == cell[0] and row[1] != cell[1]:
        return True
    # First mismatch positions can differ on the exact same verified draw.
    a, b = row[2], cell[2]
    return a is not None and b is not None and a[0] == b[0] and a[1] != b[1]


def own_gaps(report: dict) -> list[tuple[dict, dict]]:
    """The ``(cell, feature)`` gaps of the matrix that no row has and the target's stages allow."""
    keyed = pairs.keys(report["backends"])
    sources: dict[str, dict] = defaultdict(dict)
    targets: dict[str, dict] = defaultdict(dict)
    for row in report["backends"]:
        for feature, word in _measured_gaps(row, including_device_failures(row)):
            name = (feature["category"], feature["name"])
            language = row["language"]
            gap = language, feature, word
            if row["direction"] == "input":
                sources[language].setdefault(name, []).append(gap)
            elif row["direction"] == "output":
                semantic = keyed.get((language, *name))
                if semantic is not None:
                    targets[language].setdefault(semantic, []).append(gap)
    found = []
    for cell in report.get("pairs", []):
        for feature, word in _measured_gaps(cell, cell.get("features") or ()):
            name = (feature["category"], feature["name"])
            source, target = cell["source"], cell["target"]
            semantic = keyed.get((source, *name))
            rows = (
                *sources[source].get(name, ()),
                *targets[target].get(semantic, ()),
            )
            if feature["outcome"] == "refused":
                if rows or _NO_STAGE.search(
                    text.refusal_code(feature.get("detail", ""))
                ):
                    continue
            elif any(
                gap["outcome"] == "wrong"
                and causes.cause(gap, language) == causes.cause(feature, source)
                and not _different_results(row_word, word)
                for language, gap, row_word in rows
            ):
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
        or entries.MISSING in detail
        or entries.OUTPUT in detail
        or placeholders.PLACEHOLDER in detail
    )


def _translation_replay(source: str, target: str, feature: dict) -> list[str]:
    """Reproduce the matrix import, including settings absent from the shader text."""
    name = feature["name"]
    path = f"probes/{issues.kept_folder(source, 'input', name)}/probe.*"
    write = (
        f"python -m tools.coverage run --backend {source} --direction input"
        f" --feature {shlex.quote(name)} --keep probes"
    )
    importer = runner.INPUT_BACKENDS[source]
    backend = runner.OUTPUT_BACKENDS[target]
    options = runner.reported_import_options(source, feature)
    if not options:
        return [
            write,
            f"python -m crosstl translate {path} --source-backend {importer} --backend {backend} --output -",
        ]
    return [
        write,
        f"python - {path} <<'PY'",
        "import sys",
        "from crosstl import translate",
        "",
        "path, = sys.argv[1:]",
        "print(translate(",
        f"    path, source_backend={importer!r}, backend={backend!r}, format_output=False,",
        f"    source_options={options!r},",
        "), end='')",
        "PY",
    ]


def _device_replay(source: str, target: str, feature: dict) -> list[str]:
    """Replay the matrix comparison when translation alone cannot reproduce the diagnostic."""
    detail = feature.get("detail") or ""
    check = issues.device_check(detail)
    if not check:
        return []
    runtime = check[1] if check[0] == "runtime" else ""
    options = f" --runtimes {runtime} --execute" if runtime else ""
    proof = (
        "A compile-only result leaves the device failure unverified."
        if runtime
        else f"Confirm the feature's `linked` field names {text.code(check[1])} after the fix."
    )
    return [
        "",
        "Copy `coverage.json` and the full `features/` directory, including `features/pairs/`, from this"
        " measurement into `published/`. Use the matrix revision and the compilers and runtime named"
        " in the diagnostic.",
        "",
        "```bash",
        f"python -m tools.coverage run --backend {target} --pairs published/coverage.json"
        f" --feature {shlex.quote(feature['name'])}{options} --keep probes --output replay.json",
        "```",
        "",
        f"Check the {text.code(source + ' to ' + target + ' ' + feature['name'])} line for the runtime diagnostic. {proof}",
    ]


def _computes_otherwise(feature: dict) -> bool:
    """Whether ``feature`` is a construct whose translation computes something else than the target's own probe."""
    detail = feature.get("detail") or ""
    return execution.DIVERGED in detail and execution.STAND_IN in detail


def _failure_runtime(detail: str) -> str:
    """The runtime named by the execution harness, including on reports predating per-feature metadata."""
    check = issues.device_check(detail)
    return check[1] if check and check[0] == "runtime" else ""


def _matrix_item(cell: dict, feature: dict) -> str:
    item = f"{cell['source']}/{cell['target']}/{feature['name']}"
    check = issues.device_check(feature.get("detail") or "")
    return f"{check[0]}/{check[1]}/{item}" if check else item


def legacy_summary_measured(issue: Issue, scan: Scan) -> bool:
    """Older matrix summaries list a score and gap count per source, but no item marker."""
    target = issue.key.partition("/")[2]
    body = issue.body.replace("\r\n", "\n")
    header = "| From | Score | Gaps |\n| --- | --- | --- |\n"
    table = body.partition(header)[2].partition("\n\n")[0]
    closing = not any(f.key == issue.key for f in scan.findings)
    measured = defaultdict(set)
    for item in scan.observed or ():
        source, _, rest = item.partition("/")
        if rest.startswith(target + "/"):
            measured[source].add(rest.partition("/")[2])

    sources = {}
    total = 0
    for line in table.splitlines():
        row = re.fullmatch(
            r"\| \[([^\]]+)\]\(https://github\.com/[^/]+/[^/]+/blob/coverage/pairs/"
            r"(\w+)-to-(\w+)\.md\) \| (\d{1,3}\.\d) % \| (\d{1,6}) \|",
            line,
        )
        if not row:
            return False
        label, source, destination, score, count = row.groups()
        if destination != target or label != text.name(source) or label in sources:
            return False
        sources[label] = source
        gaps = int(count)
        if not gaps:
            continue
        total += gaps
        # For a fixed gap count the percentage increases with the number measured.
        # A smaller score at the old count proves this rerun omitted some measurements.
        size = len(measured[source])
        if size < gaps or round(100.0 * (size - gaps) / size, 1) < float(score):
            return False
        # Newly listed features can replace earlier failures in the count. An untested
        # feature on this route could still be the last gap in an unnamed group.
        if closing and any(
            item.startswith(f"{source}/{target}/") for item in scan.unmeasured
        ):
            return False
    if (
        not total
        or issue.title
        != f"Every language to {text.name(target)}: {text.count(total, 'gap')}"
    ):
        return False
    # A list of individual refusals identifies probes even when the total is unchanged.
    return all(
        label in sources and name in measured[sources[label]]
        for label, name in re.findall(r"^- ([^`\n]+) `([^`\n]+)`: ", body, re.M)
    )


def previous_matrix_items(
    key: str, body: str, items: frozenset[str]
) -> frozenset[str] | None:
    """Older runtime issues named the device in the diagnostic and omitted it from the item marker."""
    if key.count("/") != 2:
        return items
    diagnostic = body.replace("\r\n", "\n").partition("```text\n")[2].partition("\n")[0]
    device = _failure_runtime(diagnostic)
    if not device and not key.startswith("construct/") and " --execute " not in body:
        return items
    # An edited report without probe identities or an identifiable runtime cannot establish a fix.
    if not items or (
        not device and any(not item.startswith("runtime/") for item in items)
    ):
        return None
    prefix = f"runtime/{device}/"
    return frozenset(
        item if item.count("/") < 2 or item.startswith("runtime/") else prefix + item
        for item in items
    )


def _construct(
    source: str,
    name: str,
    gaps: list[tuple[dict, dict]],
    repository: str,
    mismatches: set[str],
) -> Finding:
    """The issue for the construct ``name`` of ``source``, which computes something else in the targets of ``gaps``."""
    key = make_key("construct", source, name)
    items = {_matrix_item(c, f) for c, f in gaps}
    targets = [cell["target"] for cell, _ in gaps]
    cell, first = gaps[0]
    target = cell["target"]
    names = text.names(text.name(t) for t in targets)
    return Finding(
        key,
        text.short(
            f"{text.name(source)} `{name}` computes something else in {names} output"
        ),
        text.body(
            [
                MARKER.format(key),
                items_marker(items),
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
                    *_translation_replay(source, target, first),
                    "```",
                    "",
                    "Compare the output with the probe by reading: a changed operator, a lost reference parameter, a"
                    " narrower type or a member at another offset are the usual causes.",
                    *_device_replay(source, target, first),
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
        recheck_after=_REFERENCE_BUILDER,
        milestone=RESULTS,
        weight=len(gaps),
        direct_evidence=not items.isdisjoint(mismatches),
    )


def matrix_key(target: str) -> str:
    return make_key("matrix", target)


def _cell_name(source: str, target: str) -> str:
    return f"{text.name(source)} to {text.name(target)}"


def _reported_exception(feature: dict) -> str:
    """Recognise the single line runner.translate records for an unexpected exception."""
    if any(
        feature.get(key)
        for key in (
            "rejected",
            "linked",
            "runtime",
            "runtime_failures",
            "unrun",
            "validation_timeout",
        )
    ):
        return ""
    return text.exception_name(feature.get("detail") or "")


def _matrix_cause(
    target: str,
    outcome: str,
    cause: str,
    gaps: list[tuple[dict, dict]],
    repository: str,
    observed: frozenset[str],
    mismatches: set[str],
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
    completion = (
        f"Each listed probe translates to {text.name(target)} that the reference tool accepts and that"
        " computes the same result, with a test for the construct."
    )
    exception = _reported_exception(first) if wrong else ""
    if exception and all(
        _reported_exception(feature) == exception for _, feature in gaps
    ):
        verdict = f"the check recorded {text.code(exception)} and could not verify {text.name(target)} output"
        completion = (
            "Each listed probe translates correctly or receives a typed diagnostic for an unsupported construct."
            " A regression test covers the case."
        )
    elif wrong:
        verdict = (
            f"CrossTL writes {text.name(target)} that the reference tool rejects or that does not do what the source does,"
            " without raising a diagnostic"
        )
    else:
        verdict = f"CrossTL refuses to write {text.name(target)}, with this diagnostic"
    items = {_matrix_item(c, f) for c, f in gaps}
    marker, batched = probes.inventory_marker(items, observed)
    if batched:
        verdict += ". Recovery requires a full rerun of the affected routes with the same probe inventory"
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
            [MARKER.format(key), marker],
            [
                [
                    f"{text.count(len(gaps), 'feature')} of the translation matrix"
                    f" {'fails' if len(gaps) == 1 else 'fail'} for one reason. When translating directly"
                    f" from {origin} to {text.name(target)}, {verdict}.",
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
                    *_translation_replay(source, target, first),
                    "```",
                    *_device_replay(source, target, first),
                ],
                [
                    "### Where to look",
                    "",
                    *text.paths(importers=sources[:4], generators=[target]),
                ],
                [
                    "### Done when",
                    "",
                    completion,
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
        direct_evidence=not items.isdisjoint(mismatches),
    )


def by_cell(gaps: list[tuple[dict, dict]], source: str) -> dict:
    return next(cell for cell, _ in gaps if cell["source"] == source)


def _matrix_tracking(
    target: str,
    cells: list[dict],
    small: list[tuple[dict, dict]],
    repository: str,
    observed: frozenset[str],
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
            " workflow measures the matrix nightly. Failures already covered by the input or output row are"
            " tracked there. The issue tracker files each remaining cause in priority order.",
        ],
        table,
    ]
    if listed:
        sections.append(
            [
                "### Single gaps",
                "",
                "These refusals each affect one feature. Check for an existing issue or a claim before starting.",
                "",
                *text.bullets(listed, 150),
            ]
        )
    items = set()
    only_stand_ins = True
    for cell in cells:
        for feature in cell["features"]:
            if feature["outcome"] in _GAPS:
                items.add(_matrix_item(cell, feature))
                only_stand_ins = only_stand_ins and _computes_otherwise(feature)
    marker, batched = probes.inventory_marker(items, observed)
    if batched:
        sections.append(
            [
                "Recovery requires a full rerun of the affected routes with the same probe inventory."
            ]
        )
    return Finding(
        key,
        f"Every language to {text.name(target)}: {text.count(gaps, 'gap')}",
        text.body(
            [MARKER.format(key), marker],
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
        recheck_after=_REFERENCE_BUILDER if only_stand_ins else (),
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
    # Only count a mismatch for a feature that ran on the named device. A different feature
    # may account for a row's entire execution count, especially in older reports.
    passed = set()
    mismatches = set()
    for cell in cells:
        for feature, device in execution_verdicts(cell):
            item = (
                f"runtime/{device}/{cell['source']}/{cell['target']}/{feature['name']}"
            )
            if feature["outcome"] == "supported":
                passed.add(item)
            else:
                detail = feature.get("detail") or ""
                if (
                    execution.failure(detail) == execution.DIVERGED
                    and _failure_runtime(detail) == device
                ):
                    mismatches.add(item)
    observed = _observed(cells, "source", "target") | passed
    findings = [
        _construct(source, name, gaps, repository, mismatches)
        for (source, name), gaps in sorted(constructs.items())
    ]
    small: dict[str, list] = defaultdict(list)
    for (target, outcome, cause), gaps in sorted(groups.items()):
        finding = _matrix_cause(
            target, outcome, cause, gaps, repository, observed, mismatches
        )
        findings.append(finding)
        if outcome == "refused" and len(gaps) == 1:
            small[target] += gaps
    by_target: dict[str, list[dict]] = defaultdict(list)
    for cell in cells:
        by_target[cell["target"]].append(cell)
    for target, found in sorted(by_target.items()):
        if any(c["counts"]["refused"] + c["counts"]["wrong"] for c in found):
            findings.append(
                _matrix_tracking(target, found, small[target], repository, observed)
            )
    unmeasured = frozenset(
        f"{cell['source']}/{cell['target']}/{feature['name']}"
        for cell in cells
        for feature in cell["features"]
        if feature["outcome"] == "untested" or _pending_validation(cell, feature)
    )
    measured = tuple(matrix_key(target) for target in sorted(by_target))
    # A matrix measured without a runtime shows nothing about what its translations compute.
    ran = {
        f"{make_key('construct', cell['source'])}/"
        for cell in cells
        if cell.get("executed") and execution.stands_in(cell["source"], cell["target"])
    }
    stamp = report.get("matrix")
    return Scan(
        "translation matrix",
        findings,
        tuple(f"{key}/" for key in measured) + measured + tuple(sorted(ran)),
        "No cell of the translation matrix fails this way any more, so the issue is closed.",
        unmeasured,
        stamp.get("commit", "") if isinstance(stamp, dict) else "",
        observed=probes.observations(observed),
    )


def scan(
    report: dict,
    repository: str,
    *,
    published: bool = False,
    replayed: dict | None = None,
) -> list[Scan]:
    """The daily tracker verifies all published sections together after extracting their findings."""
    measured = matrix(replayed or report, repository)
    if replayed is not None:
        # A different output is not a passing check. Keep every existing report intact.
        measured = replace(measured, create_only=True)
    return [
        rows(report, repository),
        measured,
        *probes.scan(report, repository, published=published),
        *runtime.scan(report, repository, published=published),
    ]
