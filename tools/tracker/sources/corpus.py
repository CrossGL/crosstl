"""Third-party programs that do not translate (``tests/conformance/corpus``).

One finding for each cause, however many programs, source languages and targets it stops, since one fix clears them
all. GLSL ES 3.00 is apart: most of what it refuses is a feature that WebGL 2 lacks, so its refusals are grouped by
diagnostic code, for someone to separate what can be rewritten from what cannot be expressed.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

MILESTONE = "Real programs"
SPEED = "Fast and small"
FIXED = "Every program this stopped translates now, so the issue is closed."
MANIFEST = Path("tests/conformance/corpus/manifest.json")
_GOOD = "usable"
# These cells say nothing about CrossTL.
_UNCHECKED = {"validator-timeout", "unvalidated", "harness-error"}
_SLOW = {"timeout": "reached the time limit"}
# Seconds after which translating one program is a problem of its own.
SLOW_SECONDS = 10
_WEBGL = "essl"
_WRONG = {
    "degraded": "loses a construct",
    "invalid": "is rejected by the target's checker",
    "translator-error": "fails without a typed diagnostic",
    "worker-crash": "crashes the translator",
}


def read(paths: Iterable[Path]) -> list[dict]:
    """The cells of one or more ``results.jsonl`` files; the first file that has a cell wins."""
    cells: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cells.setdefault(record["cell"], record)
    return list(cells.values())


def _said(record: dict) -> str:
    """The line of a cell's diagnostic that says what is wrong. A checker often names the file first."""
    lines = [
        line for line in (record.get("message") or "").splitlines() if line.strip()
    ]
    if record["outcome"] == "refused" or not lines:
        return lines[0] if lines else record["outcome"]
    errors = [line for line in lines if "error" in line.lower()]
    # The path of the artifact differs between machines and programs.
    name = re.escape(record["unit"].rsplit("/", 1)[-1])
    return re.sub(rf"\S*{name}[\w.]*", "probe.out", (errors or lines)[0].strip())


def _cause(record: dict) -> tuple[str, ...]:
    if record["target"] == _WEBGL:
        return (_WEBGL, record.get("diagnosticCode") or record["outcome"])
    return (record["outcome"], text.pattern(text.message(_said(record))))


def _projects(manifest: dict) -> dict[str, dict]:
    """The project each slice is taken from, with its unit list."""
    return {
        name: (
            manifest["projects"][part["project"]] | {
                "sources": {
                    u["path"]: u.get("source", u["path"]) for u in part["units"]
                }
            }
        )
        for name, part in manifest["slices"].items()
    }


def _program(record: dict, projects: dict[str, dict]) -> str:
    unit = f"`{record['unit']}`"
    project = projects.get(record["slice"])
    if project:
        source = project["sources"].get(record["unit"], record["unit"])
        unit = f"[{unit}]({project['repository']}/blob/{project['commit']}/{source})"
    return f"{unit} ({record['slice']})"


def _command(record: dict, targets: Iterable[str]) -> list[str]:
    return [
        "```bash",
        f"python -m tests.conformance.corpus.run --slices {record['slice']} --units {record['unit']}"
        f" --targets {','.join(sorted(targets))} --output corpus-out --no-gate",
        "```",
        "",
        "It downloads the pinned program, translates it and writes the result and the full diagnostic to"
        " `corpus-out/results.jsonl`.",
    ]


def _finding(records: list[dict], projects: dict[str, dict], repository: str):
    records = sorted(records, key=lambda r: (r["slice"], r["unit"], r["target"]))
    first = records[0]
    cause = _cause(first)
    key = make_key("corpus", text.digest(*cause))
    programs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        programs[(record["slice"], record["unit"])].append(record)
    languages = Counter(group[0]["language"] for group in programs.values())
    main = languages.most_common(1)[0][0]
    ordered = sorted(languages, key=text.name)
    targets = sorted({r["target"] for r in records}, key=text.name)
    webgl = first["target"] == _WEBGL
    refused = first["outcome"] == "refused"
    said = text.message(_said(first)) or first["outcome"]
    subject = f"Real {text.names(text.name(name) for name in ordered)} programs"
    if webgl and refused:
        code = cause[1].rsplit(".", 1)[-1].replace("-", " ")
        title = f"Real programs to WebGL: {code}"
    elif len(targets) == 1:
        title = f"{subject} to {text.name(targets[0])}: {said}"
    else:
        title = f"{subject}: {said}"
    result = (
        "CrossTL refuses to translate"
        if refused
        else f"the output of CrossTL {_WRONG.get(first['outcome'], first['outcome'])} for"
    )
    intro = [
        f"Of the third-party programs CrossTL is measured on, {result}"
        f" {text.count(len(programs), 'program')} for this reason, to"
        f" {text.names(text.name(t) for t in targets)}.",
    ]
    if webgl and refused:
        intro.append(
            "WebGL 2 shaders are GLSL ES 3.00, which has no storage buffers, compute stage or 64-bit types. Some of"
            " these programs cannot be expressed in it; others only need a rewrite. A useful first step is to say in"
            " a comment which is which."
        )
    listed = []
    for group in programs.values():
        line = _program(group[0], projects)
        detail = text.message(_said(group[0]))
        if webgl or detail != said:
            line += f": {text.code(text.short(detail, 160))}"
        listed.append(line)
    if len(programs) >= 5 or not refused:
        priority = "high" if not webgl else "medium"
    else:
        priority = "medium" if len(programs) > 1 else "low"
    effort = "large" if len(programs) >= 20 else "medium"
    return Finding(
        key,
        text.short(title),
        text.body(
            [
                MARKER.format(key),
                items_marker(r["cell"] for r in records),
            ],
            [
                intro,
                [text.fence(first.get("message") or first["outcome"])],
                ["### Programs", "", *text.bullets(listed)],
                ["### Reproduce", "", *_command(first, targets)],
                [
                    "### Where to look",
                    "",
                    *text.paths(
                        importers=ordered,
                        generators=[{_WEBGL: "webgl"}.get(t, t) for t in targets],
                    ),
                ],
                [
                    "### Done when",
                    "",
                    "The programs translate and the target's checker accepts them, with a small test that has the"
                    " construct and none of the third-party source. Where a target cannot express a program, the"
                    " diagnostic says so and what to change.",
                ],
            ],
            repository,
            "every program listed here translates",
        ),
        (
            LABEL,
            "corpus",
            "enhancement" if refused else "bug",
            *dict.fromkeys(
                text.backend_label(name)
                for name in (*ordered, *(targets if len(targets) == 1 else ()))
            ),
            f"priority:{priority}",
            f"effort:{effort}",
            *(("help wanted",) if effort != "large" else ()),
        ),
        parent=make_key("corpus", "webgl" if webgl else main),
        milestone=MILESTONE,
        weight=len(programs),
    )


def _tracking(source: str, records: list[dict], repository: str) -> Finding:
    key = make_key("corpus", source)
    webgl = source == "webgl"
    column, field = ("From", "language") if webgl else ("To", "target")
    table = [f"| {column} | Programs | Translate |", "| --- | --- | --- |"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record[field]].append(record)
    for name in sorted(groups, key=text.name):
        good = sum(r["outcome"] == _GOOD for r in groups[name])
        table.append(f"| {text.name(name)} | {len(groups[name])} | {good} |")
    subject = (
        "Real programs to WebGL" if webgl else f"Real {text.name(source)} programs"
    )
    title = f"{subject} translate"
    return Finding(
        key,
        title,
        text.body(
            [MARKER.format(key), items_marker(_slice(r["slice"]) for r in records)],
            [
                [
                    "The corpus holds shaders and kernels from public projects at pinned commits. A program counts as"
                    " translated when the target's own checker accepts the output. Programs with a stage the target"
                    " does not have are left out. Each cause of a failure is a sub-issue, the one that stops most"
                    " programs first in priority.",
                ],
                table,
                [
                    "```bash",
                    "python -m tests.conformance.corpus.run --output corpus-out --no-gate",
                    "```",
                ],
            ],
            repository,
            "every program translates",
        ),
        (LABEL, "corpus", "enhancement", text.backend_label(source)),
        milestone=MILESTONE,
        structural=True,
    )


def _slow(source: str, records: list[dict], projects, repository: str) -> Finding:
    """Programs that take too long to translate, in bands, so that timing noise does not edit the issue."""
    worst: dict[tuple[str, str], dict] = {}
    for record in records:
        unit = (record["slice"], record["unit"])
        if unit not in worst or _band(record) > _band(worst[unit]):
            worst[unit] = record
    ordered = sorted(worst.values(), key=lambda r: (-_band(r), r["slice"], r["unit"]))
    key = make_key("latency", source)
    slowest = ordered[0]
    return Finding(
        key,
        f"{text.name(source)} programs that take over {SLOW_SECONDS} seconds to translate",
        text.body(
            [MARKER.format(key), items_marker(r["cell"] for r in records)],
            [
                [
                    f"{text.count(len(ordered), 'real program')} from {text.name(source)} took more than"
                    f" {SLOW_SECONDS} seconds to translate, or reached the time limit, on the CI runner.",
                ],
                [
                    "### Programs",
                    "",
                    *text.bullets(
                        f"{_program(r, projects)} to {text.name(r['target'])}: "
                        + _SLOW.get(r["outcome"], f"over {_band(r)} seconds")
                        for r in ordered
                    ),
                ],
                [
                    "### Reproduce",
                    "",
                    *_command(slowest, [slowest["target"]]),
                    "",
                    "Run the translation under `python -m cProfile -s cumulative -m crosstl translate ...` to see"
                    " where the time goes.",
                ],
                [
                    "### Done when",
                    "",
                    f"Every program translates in under {SLOW_SECONDS} seconds with the same output, and"
                    " `tests/conformance/corpus/budgets.json` is tightened to match.",
                ],
            ],
            repository,
            f"no program takes over {SLOW_SECONDS} seconds",
        ),
        (
            LABEL,
            "corpus",
            "performance",
            text.backend_label(source),
            "priority:high" if len(ordered) >= 5 else "priority:medium",
            "effort:large",
        ),
        parent="epic/performance",
        milestone=SPEED,
        weight=len(ordered),
    )


def _slice(name: str) -> str:
    """The item that stands for a whole slice on a tracking issue."""
    return f"slice:{name}"


def _band(record: dict) -> int:
    if record["outcome"] in _SLOW:
        return 1_000_000
    seconds = record.get("seconds") or 0
    return max(
        (limit for limit in (0, 10, 30, 60, 120, 300) if seconds > limit), default=0
    )


def scan(
    records: list[dict], manifest: dict, repository: str, commit: str = ""
) -> list[Scan]:
    projects = _projects(manifest)
    cells = [
        r
        for r in records
        if r["feasibility"] == "feasible" and r["outcome"] not in _UNCHECKED
    ]
    causes: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    slow: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, list[dict]] = defaultdict(list)
    for record in cells:
        sources["webgl" if record["target"] == _WEBGL else record["language"]].append(
            record
        )
        if _band(record) >= SLOW_SECONDS:
            slow[record["language"]].append(record)
        if record["outcome"] not in (_GOOD, *_SLOW):
            causes[_cause(record)].append(record)
    findings = [_finding(group, projects, repository) for group in causes.values()]
    findings += [
        _tracking(source, group, repository)
        for source, group in sorted(sources.items())
        if any(r["outcome"] != _GOOD for r in group)
    ]
    findings += [
        _slow(source, group, projects, repository)
        for source, group in sorted(slow.items())
    ]
    # An issue stays open while one of its cells has no result in this run, such as a slice that was not run.
    expected = {
        f"{name}:{unit['path']}|{target}"
        for name, part in manifest["slices"].items()
        for unit in part["units"]
        for target in ("metal", "hlsl", "glsl", "essl", "spirv")
    }
    # A slice summary spans multiple platforms. A single passing target cannot resolve the other targets.
    reported = {
        r["cell"]
        for r in records
        if r["feasibility"] != "feasible" or r["outcome"] not in _UNCHECKED
    }
    skipped = {cell.partition(":")[0] for cell in expected - reported}
    observed = {r["cell"] for r in cells}
    unmeasured = expected - observed | {_slice(s) for s in skipped}
    observed.update(_slice(s) for s in set(manifest["slices"]) - skipped)
    return [
        Scan(
            "corpus",
            findings,
            ("corpus/", "latency/") if cells else (),
            FIXED,
            frozenset(unmeasured),
            commit,
            observed=frozenset(observed),
        )
    ]
