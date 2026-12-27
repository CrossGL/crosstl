"""Track missing native evidence separately from wrong translations and typed refusals.

A validator can reject the original probe, or a runtime can fail to compare two accepted shaders. Either
leaves the result unknown. Keep the same issue across changes in compiler wording and across the two rows that
use a probe. Resolve each item only when a later report actually measures that direction on that runtime.
"""

from __future__ import annotations

import re
import shlex
from collections import defaultdict
from dataclasses import dataclass, replace

from tools.coverage import ir, linking

from .. import coverage_revisions, text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

_RUNTIME = re.compile(r"on ([a-z][a-z0-9-]*), (.+)")
_MISSING = re.compile(r"([\w.+-]+(?: or [\w.+-]+)*) is not installed\b")
_MEASURED = {"supported", "wrong", "refused"}
# A runtime can reject an unsupported native instruction. Only a failed check belongs here.
# Translated shader timeouts and runtime errors require positive native execution evidence.
_EXECUTION = re.compile(
    r"(?:(?:its native probe|the translation) did not run \((?:invalid|harness-error)\)"
    r"|its native probe did not run \((?:timeout|runtime-error)\)"
    r"|the harness recorded no run of .+|.+ writes? no SPIR-V for it"
    r"|the runtime compiles the translation only at a lower version.*)"
)
_LINKING = (
    "the driver stopped while linking",
    "the driver compiles the translation only at a lower version",
    linking.DRIVER,
    linking.UNLINKED,
)


@dataclass(frozen=True)
class _Probe:
    language: str
    direction: str
    name: str
    category: str
    reason: str
    runtime: str = ""
    source: str = ""
    check: str = ""

    @property
    def item(self) -> str:
        route = (
            f"{self.source}/{self.language}"
            if self.source
            else f"{self.language}/{self.direction}"
        )
        device = f"{self.check}/{self.runtime}/" if self.runtime else ""
        return f"{device}{route}/{self.category}/{self.name}"

    def command(self) -> str:
        route = (
            "--pairs published/coverage.json"
            if self.source
            else f"--direction {self.direction}"
        )
        run = " --execute" if self.runtime else ""
        if self.check == "runtime":
            run += f" --runtimes {self.runtime}"
        return (
            f"python -m tools.coverage run --backend {self.language} {route}"
            f" --feature {shlex.quote(self.name)}{run} --keep probes --output check.json"
        )

    def description(self) -> str:
        route = (
            f"{text.name(self.source)} to {text.name(self.language)}"
            if self.source
            else self.direction
        )
        return f"{route} {text.code(text.short(self.name))}"


def _batches(items: set[str] | frozenset[str]) -> dict[str, str]:
    """An exceptional checker outage can affect thousands of probes. Keep the exact inventory per route."""
    routes = defaultdict(list)
    for item in items:
        segments = 4 if item.startswith(("runtime/", "linked/")) else 2
        route = "/".join(item.split("/", segments)[:segments])
        routes[route].append(item)
    return {
        route: "batch/" + text.digest(*sorted(names)) for route, names in routes.items()
    }


def inventory_marker(
    items: set[str], observed: set[str] | frozenset[str]
) -> tuple[str, bool]:
    """Record individual gaps when possible, otherwise require complete evidence for each affected route."""
    marker = items_marker(items)
    if len(marker) > 24_000:
        marker = items_marker(text.digest(item) for item in items)
    batched = len(marker) > 45_000
    if batched:
        expected = _batches(observed | items)
        marker = items_marker(expected[route] for route in _batches(items))
    return marker, batched


def _finding(
    key: str,
    probes: list[_Probe],
    repository: str,
    missing_ir: set[str],
    observed: set[str],
) -> Finding:
    probes.sort(key=lambda p: p.item)
    items = {p.item for p in probes}
    marker, batched = inventory_marker(items, observed)
    first = probes[0]
    matrix = bool(first.source)
    if matrix:
        tool = first.reason.partition(" is not installed")[0]
        title = f"Provide {tool} for translation matrix checks"
    elif first.check == "linked":
        title = f"Check {text.name(first.language)} probe linking on {first.runtime}"
    elif first.runtime:
        title = (
            f"Restore {text.name(first.language)} probe comparisons on {first.runtime}"
        )
    else:
        title = f"Check unmeasured native {text.name(first.language)} probes"
    groups: dict[str, list[str]] = defaultdict(list)
    for probe in probes:
        groups[probe.reason.splitlines()[0]].append(probe.description())
    listed = []
    for reason, names in sorted(
        groups.items(), key=lambda entry: (-len(entry[1]), entry[0])
    ):
        shown = ", ".join(names[:10])
        more = f" and {len(names) - 10} more" if len(names) > 10 else ""
        listed.append(f"{text.code(text.short(reason, 260))} — {shown}{more}")
    intro = [
        f"The coverage workflow could not verify {text.count(len(probes), 'probe')}. "
        "A missing check leaves the result unknown. A compiler or driver limitation can also cause this."
    ]
    if batched:
        intro.append(
            "This outage covers too many probes to list individually. Recovery requires a complete rerun "
            "of the same probe inventory for each affected route."
        )
    languages = {p.language for p in probes} | {p.source for p in probes if p.source}
    if any(
        p.direction == "output" and f"{p.language}/{p.name}" in missing_ir
        for p in probes
    ):
        languages.add(ir.LANGUAGE)
        intro.append(
            "The CrossGL IR row also lacks evidence for operations behind these probes."
        )
    setup = []
    if matrix:
        setup = [
            "Use the published coverage branch, including its split feature files, to select the matrix cells.",
            "",
        ]
    done = (
        "the named checker returns a verdict for every listed probe"
        if first.runtime
        else "the checker returns a verdict for every listed probe"
    )
    return Finding(
        key,
        text.short(title),
        text.body(
            [MARKER.format(key), marker],
            [
                intro,
                [
                    "### Reproduce",
                    "",
                    *setup,
                    "```bash",
                    *(
                        [
                            "git fetch origin coverage",
                            "git worktree add --detach published FETCH_HEAD",
                        ]
                        if matrix
                        else []
                    ),
                    first.command(),
                    "```",
                    "",
                    text.fence(
                        re.sub(
                            r"crosstl-coverage-execution-[\w-]+",
                            "crosstl-coverage-execution",
                            first.reason,
                        )
                    ),
                ],
                ["### Affected checks", "", *text.bullets(listed, 6)],
                [
                    "### What to check",
                    "",
                    "Reproduce the first case with the pinned tools from the coverage workflow. Check the native "
                    "probe, compiler options and runner capabilities before changing the translator. Preserve the "
                    "reference check and add a regression test. If the device cannot implement this operation, "
                    "document the limitation and which device can exercise it.",
                ],
            ],
            repository,
            done,
        ),
        (
            LABEL,
            "enhancement",
            "area:ci",
            *sorted({text.backend_label(l) for l in languages}),
            (
                "priority:medium"
                if matrix or any("harness-error" in cause for cause in groups)
                else "priority:low"
            ),
            "effort:medium",
        ),
        weight=len(probes),
    )


def _devices(value: str) -> set[str]:
    return {device.strip() for device in value.split(",")} - {""}


def _checked(row: dict, field: str, device: str) -> bool:
    """A feature's device name alone cannot establish a successful measurement."""
    if field == "linked":
        count = row.get("linked")
        return (
            type(count) is int
            and count > 0
            and device in _devices(row.get("linker", ""))
        )
    count = (row.get("executions") or {}).get(device)
    total = row.get("executed")
    return (
        row.get("executes") is True
        and type(total) is int
        and type(count) is int
        and 0 < count <= total
    )


def _checks(
    row: dict, feature: dict, probe: _Probe, groups: dict, observed: set
) -> None:
    """A missing verdict on one runtime can coexist with a measured result on another."""
    devices = {
        field: _devices(feature.get(field, "")) for field in ("runtime", "linked")
    }
    blocked = {("runtime", device) for device in feature.get("runtime_failures", {})}
    missing = {}
    for reason in sorted(set(feature.get("unrun", ()))):
        match = _RUNTIME.match(reason)
        if not match:
            continue
        device, message = match.groups()
        if any(phrase in message for phrase in _LINKING):
            field = "linked"
            actionable = not re.search(
                r"extension .+ unsupported in \w+ shader", reason
            )
        else:
            field = "runtime"
            actionable = (
                _EXECUTION.fullmatch(message)
                and "No second run repeats the kernel" not in reason
            )
        # Conflicting fields do not establish either a missing check or a recovery.
        if device in devices[field]:
            blocked.add((field, device))
        elif (
            (field, device) not in blocked
            and actionable
            and feature["outcome"] == "supported"
        ):
            missing.setdefault((field, device), reason)
    for field, names in devices.items():
        for device in names:
            if (field, device) in blocked:
                continue
            if _checked(row, field, device):
                observed.add(replace(probe, runtime=device, check=field).item)
    for (field, device), reason in missing.items():
        key = make_key("probe", probe.language, field, device)
        groups[key].append(replace(probe, reason=reason, runtime=device, check=field))


def observations(items: set[str] | frozenset[str]) -> frozenset[str]:
    """Match the earlier issue's marker even after a large outage shrinks to just one failing probe."""
    return frozenset(
        items | {text.digest(item) for item in items} | set(_batches(items).values())
    )


def rows(report: dict, repository: str) -> Scan:
    """One issue per language for native probe validation and one per language and runtime for missing verdicts."""
    groups: dict[str, list[_Probe]] = defaultdict(list)
    observed = set()
    missing_ir = set()
    for row in report["backends"]:
        language, direction = row["language"], row["direction"]
        if language == ir.LANGUAGE:
            missing_ir.update(
                m
                for f in row.get("features", ())
                if f["outcome"] == "untested"
                for m in f.get("members", ())
            )
            continue
        if not row.get("offered"):
            continue
        for feature in row.get("features", ()):
            name = feature["name"]
            detail = feature.get("detail") or ""
            probe = _Probe(language, direction, name, feature["category"], detail)
            if feature["outcome"] == "untested":
                if detail.startswith(
                    ("the probe itself is rejected:", "needs the OptiX SDK headers")
                ) or _MISSING.match(detail):
                    groups[make_key("probe", language, "validator")].append(probe)
                continue
            if feature["outcome"] in _MEASURED:
                observed.add(probe.item)
                if feature["outcome"] != "refused":
                    _checks(row, feature, probe, groups, observed)
    return Scan(
        "native probe checks",
        [
            _finding(key, probes, repository, missing_ir, observed)
            for key, probes in sorted(groups.items())
        ],
        ("probe/",),
        "Every affected native probe now has a verdict from its checker.",
        commit=report.get("commit") or "",
        observed=observations(observed),
    )


def matrix(report: dict, repository: str) -> Scan:
    """Group missing toolchains across targets. The source and target rows already cover rejected native probes."""
    groups: dict[str, list[_Probe]] = defaultdict(list)
    observed = set()
    for cell in report.get("pairs", ()):
        for feature in cell["features"]:
            reason = feature.get("detail") or ""
            probe = _Probe(
                cell["target"],
                "pair",
                feature["name"],
                feature["category"],
                reason,
                source=cell["source"],
            )
            if feature["outcome"] in _MEASURED:
                observed.add(probe.item)
            elif feature["outcome"] == "untested" and (
                missing := _MISSING.match(reason)
            ):
                groups[make_key("pair-check", missing[1])].append(probe)
    return Scan(
        "matrix probe checks",
        [
            _finding(key, probes, repository, set(), observed)
            for key, probes in sorted(groups.items())
        ],
        ("pair-check/",),
        "Every affected language pair now has a verdict for these probes.",
        commit=(report.get("matrix", report) or {}).get("commit") or "",
        observed=observations(observed),
    )


def scan(report: dict, repository: str, *, published: bool = False) -> list[Scan]:
    """Published reports have independent revisions verified together by the daily tracker."""
    sources = {"backends": rows, "pairs": matrix}
    return [
        sources[name](report, repository)
        for name, _ in coverage_revisions.sections(report, published=published)
    ]
