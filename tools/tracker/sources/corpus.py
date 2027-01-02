"""Third-party programs that do not translate (``tests/conformance/corpus``).

One finding for each cause, however many programs, source languages and targets it stops, since one fix clears them
all. GLSL ES 3.00 is apart: most of what it refuses is a feature that WebGL 2 lacks, so its refusals are grouped by
diagnostic code, for someone to separate what can be rewritten from what cannot be expressed.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

MILESTONE = "Real programs"
SPEED = "Fast and small"
FIXED = "The affected corpus checks have run again without this failure, so the issue is closed."
MANIFEST = Path("tests/conformance/corpus/manifest.json")
_GOOD = "usable"
# These are gaps in the checks themselves. They cannot settle a translator issue.
_UNCHECKED = {
    "validator-timeout": "checker exceeded the time limit",
    "unvalidated": "checker was unavailable",
    "harness-error": "test harness failed",
}
_VALIDATED = {"usable", "degraded", "invalid"}
_CRASHES = {"worker-crash", "translator-error"}
# The checked kernels of a file that is too large to translate whole in the time limit.
_SAMPLED = "sampled"
_SLOW = {
    "timeout": "timeout",
    _SAMPLED: (
        "too large to translate whole, so a sample of its kernels is checked, and works"
    ),
}
# A truncated compiler log can end here for entirely unrelated failures.
_ERROR_LIMIT = re.compile(
    r"too many errors emitted(?:, stopping now)?(?: \[-ferror-limit=\])?"
)
# Seconds after which translating one program is a problem of its own.
SLOW_SECONDS = 10
_WEBGL = "essl"
_DOUBLE_ATOMIC = re.compile(
    r"metal output cannot write the atomic '(atomic[A-Z][A-Za-z]*)' on a double: "
    r"Metal has no double type \(Metal Shading Language Specification, section 2\.1\) "
    r"\(target metal\) \[project\.translate\.metal-double-unsupported\]"
)
_HLSL_OVERLAP = re.compile(
    r"Conflicting HLSL resource binding for '([^']+)': register ([btsu]) ([0-9]{1,10}) "
    r"overlaps '([^']+)' register \2 ([0-9]{1,10})-([0-9]{1,10})"
)
_DIRECTX_OVERLAP = re.compile(
    r"Conflicting DirectX resource binding for '([A-Za-z_]\w*)': ([btsu])([0-9]{1,10}) "
    r"overlaps '([A-Za-z_]\w*)' \2([0-9]{1,10})-\2([0-9]{1,10}) "
    r"\(\1: @register\(\2\3\) on resource \1; \4: @register\(\2\5\) on resource \4\)"
)
_WRONG = {
    "degraded": "loses a construct",
    "invalid": "is rejected by the target's checker",
    "translator-error": "fails without a typed diagnostic",
    "worker-crash": "crashes the translator",
}


def read(paths: Iterable[Path]) -> list[dict]:
    """The cells of one or more ``results.jsonl`` files; the first file that has a cell wins."""
    from tests.conformance.corpus.run import CODES, TARGETS

    cells: dict[str, dict] = {}
    for path in paths:
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            identity = f"{record['slice']}:{record['unit']}|{record['target']}"
            errors = record.get("errors", [])
            if (
                record["cell"] != identity
                or identity in seen
                or not all(
                    isinstance(record[field], str) and record[field]
                    for field in ("slice", "unit")
                )
                or any(
                    record.get(field) is not None and not isinstance(record[field], str)
                    for field in ("message", "diagnosticCode")
                )
                or not isinstance(errors, list)
                or not all(isinstance(error, str) for error in errors)
                or record["outcome"] not in CODES
                or record["target"] not in TARGETS
                or record["language"] not in text.IMPORTERS
                or record["feasibility"] not in {"feasible", "partial", "infeasible"}
            ):
                raise ValueError(f"Invalid corpus measurement for {identity}")
            seen.add(identity)
            cells.setdefault(identity, record)
    return list(cells.values())


def _double_atomic(record: dict) -> str:
    """The software double pass can reject an atomic before Metal checks the buffer."""
    if (
        record["language"] == "cuda"
        and record["target"] == "metal"
        and record["outcome"] == "refused"
        and record.get("diagnosticCode") == "project.translate.metal-double-unsupported"
        and record.get("exception") == "DoubleUnsupportedError"
        and not record.get("errors")
        and (match := _DOUBLE_ATOMIC.fullmatch(record.get("message") or ""))
    ):
        return match[1]
    return ""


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


def _register_overlap(record: dict, message: str) -> re.Match | None:
    if record["language"] != "hlsl" or record["outcome"] != "refused":
        return None
    code = record.get("diagnosticCode")
    if record["target"] == "glsl" and code == "project.translate.hlsl-register-overlap":
        return _HLSL_OVERLAP.fullmatch(message)
    if record["target"] == "hlsl" and code == "project.translate.directx-refused":
        # The generic DirectX code covers other failures too. Require both original
        # resource names and their explicit, unqualified register declarations.
        return _DIRECTX_OVERLAP.fullmatch(record.get("message") or "")
    return None


def _cause(record: dict) -> tuple[str, ...]:
    if record["target"] == _WEBGL:
        return (_WEBGL, record.get("diagnosticCode") or record["outcome"])
    message = _said(record)
    if conflict := _register_overlap(record, message):
        from tests.conformance.corpus import checks

        # On these Vulkan stages GLSL and HLSL report the array range. Preserve the
        # SPIR-V key even on a partial run. Unqualified HLSL registers use space 0.
        name, bank, slot, array, start, end = conflict.groups()
        stages = record.get("stages")
        if (
            isinstance(stages, list)
            and stages
            and all(
                isinstance(stage, str) and stage in checks.VULKAN_ONLY_STAGES
                for stage in stages
            )
            and int(start) <= int(slot) <= int(end)
        ):
            message = f"HLSL resources '{array}' and '{name}' both claim register {bank}{slot} in space0"
    # Quoted program names are normally disposable. An atomic names the failed
    # operation itself. Keep the existing typed key for the published atomicAdd.
    if (operation := _double_atomic(record)) and operation != "atomicAdd":
        message = message.replace(f"'{operation}'", operation)
    cause = (record["outcome"], text.pattern(text.message(message)))
    if cause[0] == "invalid" and _ERROR_LIMIT.fullmatch(cause[1]):
        # The first structured error may be absent on an older run. Keep the
        # unit and target stable when a later run supplies the real error.
        return (*cause, record["cell"])
    return cause


def _diagnostic(record: dict) -> str:
    """The first structured checker error often falls outside the last 600 characters of its log.

    A later run with a better excerpt can still update the affected program in place.
    """
    errors = record.get("errors") or []
    return text.message(errors[0] if errors else _said(record)) or record["outcome"]


# check_glsl and check_essl may pass a temporary copy of the artifact to glslang.
_GLSL_COPY = re.compile(
    r" -S [a-z]+ (/[^\r\n]*/crosstl-(?:glslang|webgl)-[a-z0-9_]{8}/([^/\r\n]+\.glsl))$"
)


def _display(record: dict, *, shared_title: bool = False) -> tuple[str, str]:
    """The headline and excerpt for one program. Keep the original evidence for grouping and recovery."""
    errors = record.get("errors") or []
    excerpt = "\n".join(errors) or record.get("message") or record["outcome"]
    said = _diagnostic(record)
    if record["outcome"] != "invalid":
        return said, excerpt
    if record["target"] == "hlsl" and said == "validation errors":
        # DXC starts unrelated rejections with the same banner. Keep each
        # program's numbers beside its name when several share one issue.
        if shared_title:
            return "DXC validation errors", excerpt
        for error in errors or re.findall(r"(?m)^error:[ \t]*([^\r\n]+)", excerpt):
            detail = text.message(error)
            if detail and detail != said:
                return detail, excerpt
    commands = record.get("commands")
    if record["target"] in {"glsl", _WEBGL} and isinstance(commands, list):
        for command in commands:
            if not isinstance(command, str) or not (copy := _GLSL_COPY.search(command)):
                continue
            source, name = copy.groups()
            if said.startswith(source + ":"):
                said = text.message(said.removeprefix(source))
            excerpt = excerpt.replace(source, name)
    return said, excerpt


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


def _command(
    record: dict, targets: Iterable[str], *, repeated: bool = False
) -> list[str]:
    output = "repeated-cost" if repeated else "corpus-out"
    workers = " --workers 1" if repeated else ""
    return [
        "```bash",
        f"python -m tests.conformance.corpus.run --slices {shlex.quote(record['slice'])} --units {shlex.quote(record['unit'])}"
        f" --targets {shlex.quote(','.join(sorted(targets)))}{workers} --output {output} --no-gate",
        "```",
        "",
        "It downloads the pinned program, translates it and writes the result and the full diagnostic to"
        f" `{output}/results.jsonl`.",
    ]


def _route(record: dict) -> str:
    return f"slice:{record['slice']}|{record['target']}"


def previous_items(body: str, items: frozenset[str]) -> frozenset[str]:
    """An older invalid or degraded output report used bare translation markers."""
    if not items or all(item.startswith("check/") for item in items):
        return items
    # A partial update can insert a list of pending programs before the introduction.
    # Read only the generated introduction, never a quoted compiler diagnostic.
    start = "Of the third-party programs CrossTL is measured on, "
    intro = next((line for line in body.splitlines() if line.startswith(start)), "")
    if not intro.startswith(
        (
            start + "the output of CrossTL is rejected by the target's checker for ",
            start + "the output of CrossTL loses a construct for ",
        )
    ):
        return items
    return frozenset(
        item if item.startswith("check/") else "check/" + item for item in items
    )


def _sample_markers(record: dict) -> tuple[str, str]:
    """Identify a sampler request and, separately, the kernels its checker saw."""
    sample = record.get("sample")
    if not isinstance(sample, dict):
        return "", ""
    count, source = sample.get("count"), sample.get("sha256")
    if (
        type(count) is not int
        or count <= 0
        or not isinstance(source, str)
        or not re.fullmatch("[0-9a-f]{64}", source)
    ):
        return "", ""
    request = f"sample/{text.digest(source, str(count))}/"
    total, names = record.get("kernels"), sample.get("entries")
    if (
        type(total) is not int
        or total <= count
        or not isinstance(names, list)
        or len(names) != count
        or not all(
            isinstance(name, str) and name.strip() and "\0" not in name
            for name in names
        )
        or len(set(names)) != count
    ):
        return request, ""
    return request, f"sample/{text.digest(request, str(total), *sorted(names))}/"


def _sample_passed(record: dict) -> bool:
    """A sample is checked one artifact at a time. Require at least one native check per entry."""
    commands = record.get("commands")
    return (
        isinstance(commands, list)
        and len(commands) >= record["sample"]["count"]
        and all(isinstance(cmd, str) and cmd.strip() for cmd in commands)
        and record.get("markers") == 0
        and not record.get("diagnosticCode")
        and not record.get("exception")
        and not record.get("errors")
        and not re.search(r"\berror\s*:", record.get("message") or "", re.IGNORECASE)
    )


def _members(
    records: list[dict], prefix: str = "", *, cpu: frozenset[str] = frozenset()
) -> str:
    """Large groups identify the affected slice and target. Clearing them requires a complete rerun of each."""

    def item(record: dict) -> str:
        return "time/cpu/" if record["cell"] in cpu else prefix

    def member(record: dict) -> str:
        # Time limits remain whole-file obligations. An accepted sample is
        # itself an outstanding latency issue.
        scope = ""
        if record.get("sample") and prefix != "time/":
            request, checked = _sample_markers(record)
            scope = checked if prefix == "check/" else request
        return item(record) + scope + record["cell"]

    marker = items_marker(member(r) for r in records)
    if len(marker) > (48_000 if prefix == "check/" else 25_000):
        marker = items_marker(item(r) + _route(r) for r in records)
    return marker


def _finding(
    records: list[dict],
    projects: dict[str, dict],
    repository: str,
    *,
    prior_key: str = "",
):
    records = sorted(records, key=lambda r: (r["slice"], r["unit"], r["target"]))
    first = records[0]
    cause = _cause(first)
    key = prior_key or make_key("corpus", text.digest(*cause))
    previous = defaultdict(list)
    if not prior_key:
        for row in records:
            # Reconstruct the earlier DirectX-only issue only for these repeated
            # collisions. The planner checks its original body and ownership.
            if row["target"] == "hlsl" and _register_overlap(row, _said(row)):
                legacy = make_key(
                    "corpus",
                    text.digest(row["outcome"], text.pattern(text.message(_said(row)))),
                )
                if legacy != key:
                    previous[legacy].append(row)
    programs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        programs[(record["slice"], record["unit"])].append(record)
    first_targets = {r["target"] for r in programs[(first["slice"], first["unit"])]}
    languages = Counter(group[0]["language"] for group in programs.values())
    main = languages.most_common(1)[0][0]
    ordered = sorted(languages, key=text.name)
    targets = sorted({r["target"] for r in records}, key=text.name)
    webgl = first["target"] == _WEBGL
    refused = first["outcome"] == "refused"
    said, excerpt = _display(
        first, shared_title=len(programs) > 1 and len(targets) == 1
    )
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
        if len(targets) > 1:
            line += " to " + text.names(text.name(r["target"]) for r in group)
        detail, _ = _display(group[0])
        if webgl or detail != said:
            line += f": {text.code(text.short(detail, 160))}"
        listed.append(line)
    if first["outcome"] in _CRASHES:
        priority = "high"
    elif len(programs) >= 5 or not refused:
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
                _members(records, "check/" if first["outcome"] in _VALIDATED else ""),
            ],
            [
                intro,
                [text.fence(excerpt)],
                ["### Programs", "", *text.bullets(listed)],
                ["### Reproduce", "", *_command(first, first_targets)],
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
        previous=tuple(
            _finding(previous[old], projects, repository, prior_key=old)
            for old in sorted(previous)
        ),
        previous_cell_key=(
            make_key("corpus", text.digest(*cause[:2])) if len(cause) == 3 else ""
        ),
    )


def _tracking(source: str, records: list[dict], repository: str) -> Finding:
    key = make_key("corpus", source)
    webgl = source == "webgl"
    column, field = ("From", "language") if webgl else ("To", "target")
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record[field]].append(record)
    columns = {"Translate": _GOOD}
    if any(r["outcome"] == _SAMPLED for r in records):
        columns["A sample of kernels translates"] = _SAMPLED
    table = [
        f"| {column} | Programs | {' | '.join(columns)} |",
        "| --- | --- |" + " --- |" * len(columns),
    ]
    for name in sorted(groups, key=text.name):
        counts = [
            sum(r["outcome"] == outcome for r in groups[name])
            for outcome in columns.values()
        ]
        cells = " | ".join(map(str, (text.name(name), len(groups[name]), *counts)))
        table.append(f"| {cells} |")
    subject = (
        "Real programs to WebGL" if webgl else f"Real {text.name(source)} programs"
    )
    title = f"{subject} translate"
    return Finding(
        key,
        title,
        text.body(
            [
                MARKER.format(key),
                items_marker(_route(r) for r in records if r["outcome"] != _GOOD),
            ],
            [
                [
                    "The corpus holds shaders and kernels from public projects at pinned commits. A program counts as"
                    " translated when the target's own checker accepts the output. Unsupported stages only enter"
                    " this table for crashes and timeouts. Each cause of a failure is a sub-issue, the one that stops most"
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


def _unchecked(
    target: str, outcome: str, records: list[dict], projects: dict, repository: str
) -> Finding:
    """A missing native tool can affect a whole platform. Give it one issue, not one per program."""
    records = sorted(records, key=lambda r: r["cell"])
    first = records[0]
    key = make_key("corpus-check", target, outcome)
    reason = _UNCHECKED[outcome]
    return Finding(
        key,
        f"The {text.name(target)} corpus {reason}",
        text.body(
            [MARKER.format(key), _members(records, "check/")],
            [
                [
                    f"The {text.name(target)} {reason} for {text.count(len(records), 'program')}."
                    " The corpus could not verify the generated shaders. Translator issues for these cells stay open."
                ],
                [text.fence(first.get("message") or outcome)],
                [
                    "### Affected programs",
                    "",
                    *text.bullets((_program(r, projects) for r in records), 12),
                ],
                ["### Reproduce", "", *_command(first, [target])],
                [
                    "### Where to look",
                    "",
                    "- The native checker in `tests/conformance/corpus/checks.py`",
                    "- Tool installation and results in `.github/workflows/corpus.yml`",
                ],
                [
                    "### Done when",
                    "",
                    "The checker returns a verdict for each affected program. Rejected shaders are tracked separately.",
                ],
            ],
            repository,
            "each affected shader has a checker verdict",
        ),
        (
            LABEL,
            "corpus",
            "bug",
            "ci-failure",
            "area:ci",
            text.backend_label(target),
            "priority:medium",
            "effort:medium",
        ),
        parent="epic/quality",
        milestone="Production ready",
        weight=len(records),
    )


def _check(record: dict) -> str:
    """A checker verdict is independent of translation and timing."""
    return "check/" + record["cell"]


def _slow(
    source: str,
    records: list[dict],
    projects,
    repository: str,
    repeated: list[list[dict]],
) -> Finding:
    """Show every slow target for a program, in bands so time fluctuations rarely edit the issue."""
    programs = defaultdict(dict)
    for record in records:
        programs[(record["slice"], record["unit"])][record["target"]] = record
    cpu = frozenset(r["cell"] for group in repeated for r in group)
    related = set()
    refusals = defaultdict(list)
    for group in repeated:
        refusals[(group[0]["slice"], group[0]["unit"])].append(group)
    records = [*records, *(r for group in repeated for r in group)]
    ordered = sorted(
        programs.keys() | refusals.keys(),
        key=lambda key: (
            -max(map(_band, programs.get(key, {}).values()), default=0),
            key,
        ),
    )
    targets = sorted({r["target"] for r in records}, key=text.name)
    table = [
        "| Program | " + " | ".join(map(text.name, targets)) + " |",
        "| --- |" + " --- |" * len(targets),
    ]

    def row(label: str, timings: dict[str, str]) -> str:
        cells = [label, *(timings.get(t, "—") for t in targets)]
        return "| " + " | ".join(cells) + " |"

    # Leave room for the cell marker, instructions and any carried-over failures from an incomplete run.
    room = text.BODY_LIMIT // 2
    for index, unit in enumerate(ordered):
        lines = []
        if entries := programs.get(unit):
            timings = {
                target: _SLOW.get(entry["outcome"], f"over {_band(entry)} s")
                for target, entry in entries.items()
            }
            lines.append(row(_program(next(iter(entries.values())), projects), timings))
        # The same program can hit different diagnostics on disjoint sets of targets.
        for group in refusals.get(unit, ()):
            representative = group[0]
            ref = make_key("corpus", text.digest(*_cause(representative)))
            related.add(ref)
            code = text.code(representative["diagnosticCode"])
            label = (
                _program(representative, projects)
                + f" — {code}, refusal {text.code(ref)}"
            )
            # Rounding up could put the displayed bound above the fastest measurement.
            bound = (100 * SLOW_SECONDS // len(group)) / 100
            lines.append(
                row(label, {r["target"]: f"over {bound:.2f} CPU s" for r in group})
            )
        line = "\n".join(lines)
        if len(line) > room:
            table += [
                "",
                f"See the [corpus artifacts](https://github.com/{repository}/actions/workflows/corpus.yml?query=branch%3Amain)"
                f" for {len(ordered) - index} more programs.",
            ]
            break
        table.append(line)
        room -= len(line) + 1
    key = make_key("latency", source)
    title = f"{text.name(source)} programs that take over {SLOW_SECONDS} seconds to translate"
    intro = []
    reproduce = []
    if programs:
        dash = (
            "A dash marks a target outside that row's group."
            if repeated
            else "A dash means the run reported no slow translation for that target."
        )
        intro.append(
            f"{text.count(len(programs), 'real program')} from {text.name(source)} took more than"
            f" {SLOW_SECONDS} seconds to process or reached the time limit on the CI runner. {dash}"
            " Timing includes the time spent diagnosing unsupported inputs."
        )
        first = programs[ordered[0]]
        reproduce = _command(next(iter(first.values())), first)
    done = f"Every program takes under {SLOW_SECONDS} seconds with the same output or typed diagnostic,"
    resolved = f"no program takes over {SLOW_SECONDS} seconds"
    if repeated:
        title = f"Reduce the cost of translating {text.name(source)} programs, including repeated refusals"
        intro.append(
            f"For {text.count(len(refusals), 'program')}, the translator spent more than {SLOW_SECONDS} CPU seconds"
            " diagnosing the same refusal across at least three targets. Each row gives a lower bound"
            " per target for one diagnostic. Check the related refusal before starting a fix."
        )
        if programs:
            reproduce += ["", "Reproduce the repeated refusal separately.", ""]
        group = repeated[0]
        reproduce += [
            *_command(group[0], (r["target"] for r in group), repeated=True),
            "",
            "Compare `diagnosticCode` and `cpuSeconds` across these targets. Multiply the shortest"
            " CPU time by the number of targets reporting the same diagnostic.",
        ]
        done = (
            f"Each translation takes under {SLOW_SECONDS} seconds. Repeated refusals cost at most"
            f" {SLOW_SECONDS} CPU seconds per program across the listed targets,"
        )
        resolved = "the individual translations and repeated refusals are within the time limits"
    return Finding(
        key,
        title,
        text.body(
            [MARKER.format(key), _members(records, "time/", cpu=cpu)],
            [
                intro,
                ["### Programs", "", *table],
                [
                    "### Reproduce",
                    "",
                    *reproduce,
                    "",
                    "Run the translation under `python -m cProfile -s cumulative -m crosstl translate ...` to see"
                    " where the time goes.",
                ],
                [
                    "### Done when",
                    "",
                    done
                    + " and `tests/conformance/corpus/budgets.json` is tightened to match.",
                ],
            ],
            repository,
            resolved,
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
        references=tuple(sorted(related)),
        milestone=SPEED,
        weight=len(ordered),
    )


def _slice(name: str) -> str:
    """The item that stands for a whole slice on a tracking issue."""
    return f"slice:{name}"


def _valid_time(seconds) -> bool:
    return type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0


def _band(record: dict) -> int:
    if record["outcome"] in _SLOW:
        return 1_000_000
    seconds = record.get("seconds")
    if not _valid_time(seconds):
        return 0
    return max(
        (limit for limit in (0, 10, 30, 60, 120, 300) if seconds > limit), default=0
    )


def _cpu_measured(record: dict) -> bool:
    """Only a working translation or a typed refusal can settle a repeated diagnosis."""
    code = record.get("diagnosticCode")
    return (
        record["feasibility"] == "feasible"
        and _valid_time(record.get("cpuSeconds"))
        and _valid_time(record.get("seconds"))
        and (
            record["outcome"] == _GOOD
            or (
                record["outcome"] == "refused"
                and isinstance(code, str)
                and text.DIAGNOSTIC_CODE.fullmatch(code) is not None
            )
        )
    )


def _repeated_costs(
    records: list[dict],
) -> tuple[dict[str, list[list[dict]]], set[str]]:
    """Find shared front-end costs that no single target's wall clock would report.

    A single outlier must not lift an otherwise cheap group over the limit. Use the
    fastest CPU sample as a lower bound for every target reporting the same cause.
    """
    groups = defaultdict(dict)
    for row in records:
        program = (row["language"], row["slice"], row["unit"])
        if (
            row["outcome"] == "refused"
            and _cpu_measured(row)
            and _band(row) < SLOW_SECONDS
        ):
            key = (program, row["diagnosticCode"], _cause(row))
            groups[key][row["target"]] = row
    repeated = defaultdict(list)
    uncertain = set()
    for (program, _, _), targets in sorted(groups.items()):
        if len(targets) < 3:
            continue
        by_cost = sorted(
            targets.values(), key=lambda row: (-row["cpuSeconds"], row["target"])
        )
        for n in range(len(by_cost), 2, -1):
            if n * by_cost[n - 1]["cpuSeconds"] > SLOW_SECONDS:
                repeated[program[0]].append(
                    sorted(by_cost[:n], key=lambda r: r["target"])
                )
                break
        else:
            # Noise can also mask a continuing problem. Wait for a full recovery.
            if sum(r["cpuSeconds"] for r in by_cost) > SLOW_SECONDS:
                uncertain.update(r["cell"] for r in by_cost)
    return repeated, uncertain


def _has_commands(record: dict) -> bool:
    commands = record.get("commands")
    return (
        isinstance(commands, list)
        and bool(commands)
        and all(isinstance(c, str) and c.strip() for c in commands)
    )


def _checker_errors(record: dict) -> bool:
    return any(error.strip() for error in record.get("errors", ())) or bool(
        re.search(r"\berror\s*:", record.get("message") or "", re.IGNORECASE)
    )


def _contradictory_check(record: dict) -> bool:
    """Older scored results can omit commands. Check explicit histories against the verdict."""
    outcome = record["outcome"]
    if (
        record["feasibility"] != "feasible"
        or outcome not in _VALIDATED
        or "commands" not in record
    ):
        return False
    if record.get("diagnosticCode") or record.get("exception"):
        return True

    message = record.get("message") or ""
    # check_essl can reject the first artifact before invoking glslang.
    bad_version = record["target"] == _WEBGL and re.fullmatch(
        r"(?:entry [^:\r\n]+: )?the WebGL 2 artifact does not begin with #version 300 es",
        message,
    )
    if outcome == "invalid":
        # Keep older compiler diagnostics even when no command was captured.
        if record["commands"] == []:
            return not (bad_version or _checker_errors(record))
        return not _has_commands(record)
    return (
        not _has_commands(record)
        or _checker_errors(record)
        or bool(bad_version)
        or (
            record["target"] == "hlsl"
            and message.rpartition("\n")[2] == "unsigned DXIL"
        )
        or (outcome == _GOOD and bool(record.get("markers")))
    )


def _checked(record: dict) -> bool:
    """Outside the scored stages require evidence that the emitted shader was checked."""
    outcome = record["outcome"]
    if record["feasibility"] == "feasible":
        return outcome in _VALIDATED
    if (
        not _has_commands(record)
        or record.get("diagnosticCode")
        or record.get("exception")
    ):
        return False
    errors = _checker_errors(record)
    if outcome == "invalid":
        return errors
    return outcome == _GOOD and not errors and not record.get("markers")


class _CorpusScan(Scan):
    """A complete success also settles older samples, even if the selection has changed."""

    def pending(self, items: frozenset[str]) -> frozenset[str]:
        pending = super().pending(items)
        if not self.observed:
            return pending
        return frozenset(
            item
            for item in pending
            if not (
                (m := re.fullmatch(r"(?:check/)?sample/[0-9a-f]{12}/(.+)", item))
                and "usable/" + m[1] in self.observed
                and "check/" + m[1] in self.observed
            )
        )


def _evidence(
    records: list[dict], manifest: dict, uncertain: set[str]
) -> tuple[frozenset[str], frozenset[str]]:
    """A result, a timing and a native checker verdict are independent observations."""
    from tests.conformance.corpus.run import TARGETS

    observed = set()
    # Legacy records of a failed worker have no kernel count. A manifest
    # requesting a sample cannot prove that the whole file was tried.
    configured = {
        f"{name}:{unit['path']}|{target}"
        for name, part in manifest["slices"].items()
        for unit in part["units"]
        for target in unit.get("kernelSamples", {})
    }
    for r in records:
        if (
            r.get("sample") is not None
            or r.get("kernels") is not None
            or r["outcome"] == _SAMPLED
            or (
                "sample" not in r
                and r["cell"] in configured
                and r["outcome"] in _CRASHES | {"refused", "timeout"}
            )
        ):
            if r["outcome"] in _SLOW:
                observed.add("time/" + r["cell"])
            if r["outcome"] == _SAMPLED:
                request, checked = _sample_markers(r)
                if checked and _sample_passed(r):
                    observed.add(request + r["cell"])
                    observed.add("check/" + checked + r["cell"])
            continue
        if r["outcome"] == _GOOD:
            observed.add("usable/" + r["cell"])
        # A translation timeout measures the delay, not whether a previous
        # refusal or crash has been fixed. Keep its time evidence below.
        if r["outcome"] not in _UNCHECKED and r["outcome"] not in _SLOW:
            observed.add(r["cell"])
        if _checked(r):
            observed.add(_check(r))
        seconds = r.get("seconds")
        if r["outcome"] in _SLOW or _valid_time(seconds):
            observed.add("time/" + r["cell"])
        if _cpu_measured(r) and r["cell"] not in uncertain:
            observed.add("time/cpu/" + r["cell"])

    missing = set()
    for name, part in manifest["slices"].items():
        for target in TARGETS:
            cells = {f"{name}:{u['path']}|{target}" for u in part["units"]}
            missing.update(cells - observed)
            if cells and cells <= observed:
                observed.add(f"slice:{name}|{target}")
            if cells and all("check/" + cell in observed for cell in cells):
                observed.add(f"check/slice:{name}|{target}")
            if cells and all("time/" + cell in observed for cell in cells):
                observed.add(f"time/slice:{name}|{target}")
            if cells and all("time/cpu/" + cell in observed for cell in cells):
                observed.add(f"time/cpu/slice:{name}|{target}")
        # Older parent issues recorded one marker for an entire slice.
        if all(f"slice:{name}|{target}" in observed for target in TARGETS):
            observed.add(_slice(name))
        else:
            missing.add(_slice(name))
    return frozenset(observed), frozenset(missing)


def scan(
    records: list[dict], manifest: dict, repository: str, commit: str = ""
) -> list[Scan]:
    original = len(records)
    records = [r for r in records if not _contradictory_check(r)]
    if skipped := original - len(records):
        print(f"::warning::Ignoring {skipped} contradictory corpus checks.")
    projects = _projects(manifest)
    causes: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    slow: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, list[dict]] = defaultdict(list)
    unchecked: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        outcome = record["outcome"]
        if _band(record) >= SLOW_SECONDS:
            slow[record["language"]].append(record)
        # An unsupported stage can justify a refusal. If CrossTL actually
        # emits code, report a native rejection without counting the route
        # in the source language's coverage totals.
        if (
            record["feasibility"] != "feasible"
            and outcome not in _CRASHES
            and outcome not in _SLOW
        ):
            if outcome == "invalid" and _checked(record):
                if not (record.get("message") or "").strip():
                    record = dict(record, message=_diagnostic(record))
                causes[_cause(record)].append(record)
            continue
        if outcome in _UNCHECKED:
            unchecked[(record["target"], outcome)].append(record)
            continue
        sources["webgl" if record["target"] == _WEBGL else record["language"]].append(
            record
        )
        if outcome not in (_GOOD, *_SLOW):
            causes[_cause(record)].append(record)
    findings = []
    for group in causes.values():
        finding = _finding(group, projects, repository)
        if (operation := _double_atomic(group[0])) and all(
            _double_atomic(r) == operation for r in group
        ):
            # The old checker reported the scalar type of the buffer target.
            # Match its *first* reason, even if other constructs were listed.
            # The planner requires an identical set of unit and target markers.
            previous = (
                "refused",
                f"buffer atomic: {operation} requires a supported scalar device/threadgroup target, got double",
            )
            if previous not in causes:
                finding = replace(
                    finding,
                    previous_cell_key=make_key("corpus", text.digest(*previous)),
                )
        findings.append(finding)
    findings += [
        _tracking(source, group, repository)
        for source, group in sorted(sources.items())
        if any(r["outcome"] != _GOOD for r in group)
    ]
    repeated, uncertain = _repeated_costs(records)
    findings += [
        _slow(source, slow[source], projects, repository, repeated[source])
        for source in sorted(slow.keys() | repeated.keys())
    ]
    findings += [
        _unchecked(target, outcome, group, projects, repository)
        for (target, outcome), group in sorted(unchecked.items())
    ]
    observed, unmeasured = _evidence(records, manifest, uncertain)
    return [
        _CorpusScan(
            "corpus",
            findings,
            ("corpus/", "latency/", "corpus-check/") if records else (),
            FIXED,
            unmeasured,
            commit,
            observed,
        )
    ]
