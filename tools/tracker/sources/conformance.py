"""Conformance failures from the committed scoreboards and the latest measurements of main.

The gate compares cells already in its scoreboard. New cases can fail on a successful run. Prefer actual translated
results where available, including cells the gate has never seen. A reference result helps explain a failure but
cannot open an issue. A typed refusal is allowed unless a working translation regressed to one.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .. import text
from ..conformance_evidence import (
    check_result,
    confirmed_driver_reference,
    confirmed_translation,
)
from ..model import (
    LABEL,
    LIMITATION,
    MARKER,
    Finding,
    Issue,
    Scan,
    items_marker,
    items_of,
    make_key,
)

MILESTONE = "Same results"
SCOREBOARDS = Path("tests/conformance/scoreboards")
CASES = Path("tests/conformance/cases")
_ACCEPTED = {"preserved", "observed", "compiled-only"}
_FINE = _ACCEPTED | {"refused"}
_MEANING = {
    "diverged": "runs and computes different values",
    "driver-rejected": "passes the checker, but the driver rejects it",
    "interface-changed": "no longer binds the buffers or constants the source binds",
    "invalid": "is rejected by the target's checker",
    "memory-corruption": "writes to an input buffer or outside its output buffer",
    "runtime-error": "fails when it runs",
    "timeout": "does not finish",
    "translator-error": "CrossTL fails without a typed diagnostic",
    "worker-error": "the worker exits without a result",
    "regressed": "CrossTL now refuses a previously accepted program",
}
_SERIOUS = {
    "diverged",
    "interface-changed",
    "memory-corruption",
    "invalid",
    "translator-error",
    "worker-error",
    "regressed",
}
_LANGUAGES = {"cgl": "crossgl"}
_GENERATED = re.compile(r"x_[a-z]+_[a-z]+_(\d+)")


def read(paths: Iterable[Path]) -> dict[str, dict]:
    """Keep the same input hashes the conformance gate checks alongside each outcome."""
    cells = {}
    for path in paths:
        board = json.loads(path.read_text(encoding="utf-8"))
        for identity, cell in board["cells"].items():
            if not isinstance(cell.get("outcome"), str):
                raise ValueError(f"Invalid outcome for {identity}")
            cells[identity] = cell
    return cells


def _inputs(cell: dict) -> tuple[str, ...]:
    """A case name can outlive a change of shader, input data or specialization constants."""
    hashes = [cell.get("sourceSHA256"), cell.get("inputSHA256")]
    if "constantsSHA256" in cell:
        hashes.append(cell["constantsSHA256"])
    if all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in hashes):
        return tuple(hashes)
    return ()


def results(path: Path, *, blocked: set[str] | None = None) -> dict[str, dict]:
    """One raw results file. The candidate scoreboard also contains stale cells from previous runs."""
    from tests.conformance import scoreboard

    records = {}
    for record in scoreboard.read_results(path):
        if record["route"] != path.parent.name:
            raise ValueError(f"Unexpected route in {path}")
        if not all(
            re.fullmatch(r"[\w.+-]+", record[name])
            for name in scoreboard.KEYS
            if name != "runtime"
        ) or not re.fullmatch(r"[\w.@+-]+", record["runtime"]):
            raise ValueError(f"Invalid conformance cell in {path}")
        identity = scoreboard.key(record)
        if record["target"] not in text.GENERATORS:
            raise ValueError(f"Unknown target in {identity}")
        if (
            record["language"] not in text.IMPORTERS
            and record["language"] not in _LANGUAGES
        ):
            raise ValueError(f"Unknown source language in {identity}")
        if not isinstance(record["outcome"], str):
            raise ValueError(f"Invalid outcome for {identity}")
        try:
            if identity in records:
                raise ValueError(f"Repeated cell {identity}")
            check_result(record)
        except ValueError:
            if blocked is None:
                raise
            blocked.add(identity)
            continue
        records[identity] = record
    return records


def _detail(record: dict) -> str:
    """A stable excerpt, without process arguments, timing or device descriptions."""
    comparison = record.get("comparison") or {}
    if (
        record.get("outcome") == "diverged"
        and {"first_index", "want", "got", "mismatches", "n"} <= comparison.keys()
    ):
        return (
            f"First difference at {comparison['first_index']}. Expected {comparison['want']},"
            f" got {comparison['got']} ({comparison['mismatches']} of {comparison['n']})."
        )
    for validation in record.get("validation", ()):
        if validation.get("status") == "rejected":
            log = validation.get("log") or ""
            if record.get("target") == "opencl":
                from tests.conformance import opencl

                return opencl.located_error(validation)
            return next(
                (line for line in log.splitlines() if "error" in line.lower()), log
            )
    for part in (record, record.get("translation"), record.get("execution")):
        if part and part.get("message"):
            return part["message"]
        if part and part.get("status") == "worker-error":
            job = part.get("process") or {}
            if job.get("returncode") is not None:
                return f"Worker exit code {job['returncode']}."
    return ""


def _heldout(identities: Iterable[str]) -> int:
    """The generator numbers each family's kernels from zero."""
    indices = (
        _GENERATED.fullmatch(identity.partition("|")[0]) for identity in identities
    )
    return max((int(match.group(1)) + 1 for match in indices if match), default=0)


def _reproduce(
    case: str,
    profiles: dict[tuple[str, str, str], set[str]],
    heldout: int,
    references: set[tuple[str, str, str]],
) -> list[str]:
    if _GENERATED.fullmatch(case):
        # Generated cases are not in the runner's --cases lookup. The count affects the seeded program sequence.
        selection = f"--heldout-per-family {heldout}"
        source = f"The runner generates `{case}` under `heldout-sources/{case}/` in each output directory."
    else:
        selection = f"--cases {case}"
        source = f"The source is in `{CASES}/{case}/`."
    lines = [
        "### Reproduce",
        "",
        f"{source} Choose the command for your platform. Check `{case}` in the output's `results.jsonl`."
        " An `unavailable` or `compiled-only` result gives no evidence of device execution.",
    ]
    # The runner defaults to any available runtime and can silently compile a device test without running it.
    # Commands for different devices may need different hosts. Each also needs a fresh output directory.
    for (target, runtime, environment), configs in sorted(profiles.items()):
        if target == "wgsl":
            lines += [
                "",
                "Install naga-cli 30.0.1 and Node.js. Run `npm ci --prefix tools/coverage/webgpu --ignore-scripts`"
                " and set `CROSSTL_COVERAGE_WEBGPU` to the absolute path of `tools/coverage/webgpu/node_modules/webgpu`."
                " Check the HLSL source separately with DXC.",
                "",
                "```bash",
                f"python -m tests.conformance.runner {selection} --targets hlsl --runtimes none --reference"
                " --output conformance-out/hlsl-source",
                "```",
            ]
        if target == "opencl":
            lines += [
                "",
                "Use clang-18 with SPIR64 half support on Linux. This checks only the OpenCL C source."
                " The original Metal kernel ran separately on Apple hardware. To repeat that check on macOS, run",
                "",
                "```bash",
                f"python -m tests.conformance.runner {selection} --targets metal --runtimes metal-apple --reference"
                " --configs strict --output conformance-out/metal-source",
                "```",
            ]
        selected = "none" if runtime.startswith("compile-only@") else runtime
        runner = (
            f"python -m tests.conformance.runner {selection} --targets {target} --runtimes {selected}"
            f" --environment {environment}"
        )
        folder = f"conformance-out/{target}-{runtime}-{environment}"
        lines += [
            "",
            "```bash",
            f"{runner} --configs {','.join(sorted(configs))} --output {folder}",
        ]
        if (target, runtime, environment) in references:
            lines.append(
                f"{runner} --configs strict --reference --output {folder}-source"
            )
        lines.append("```")
    return lines


def _measured_failure(outcome: str, record: dict) -> bool:
    """Require a live refusal of a working cell or a completed run with a failed comparison or guard."""
    if outcome == "regressed":
        return record.get("outcome") == "refused"
    execution = record.get("execution")
    if not (
        isinstance(execution, dict)
        and execution.get("status") == "executed"
        and execution.get("runtime") == record.get("runtime")
    ):
        return False
    if outcome == "memory-corruption":
        return (
            record.get("inputUnchanged") is False
            or record.get("outputGuardIntact") is False
        )
    return outcome == "diverged" and record.get("numericalMatch") is False


def _additional_mismatches(strict: dict, relaxed: dict, native: dict) -> int:
    """A lower bound on new bad positions, even if every native mismatch also occurs after translation."""
    # The reference runs in strict mode only. Require both translated modes to reproduce the entire
    # output on the same device before ranking an issue where the reference itself diverged.
    shared = (
        "sourceSHA256",
        "inputSHA256",
        "constantsSHA256",
        "host",
        "rule",
        "writableInputs",
    )
    for row in (strict, relaxed, native):
        if (
            row.get("outcome") != "diverged"
            or not _measured_failure("diverged", row)
            or row.get("inputUnchanged") is not True
            or row.get("outputGuardIntact") is not True
            or row.get("readings") != {"spec": True}
            or not row.get("rule")
            or not row.get("host")
            or any(row.get(k) != strict.get(k) for k in shared)
            or not row["execution"].get("device")
            or row["execution"]["device"] != strict["execution"]["device"]
        ):
            return 0
        for field in (
            "sourceSHA256",
            "inputSHA256",
            "artifactSHA256",
            "outputSHA256",
            "constantsSHA256",
        ):
            if field == "constantsSHA256" and field not in row:
                continue
            digest = row.get(field)
            if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
                return 0
        comparison = row.get("comparison")
        if not isinstance(comparison, dict):
            return 0
        n, count, first = (
            comparison.get(k) for k in ("n", "mismatches", "first_index")
        )
        if not (
            all(type(value) is int for value in (n, count, first))
            and 0 <= first < n
            and 0 < count <= n - first
            and {"want", "got"} <= comparison.keys()
        ):
            return 0
    if (
        native["artifactSHA256"] != native["sourceSHA256"]
        or strict["artifactSHA256"] != relaxed["artifactSHA256"]
        or strict["artifactSHA256"] == native["artifactSHA256"]
        or strict["outputSHA256"] != relaxed["outputSHA256"]
        or strict["outputSHA256"] == native["outputSHA256"]
        or strict["comparison"] != relaxed["comparison"]
        or strict["comparison"]["n"] != native["comparison"]["n"]
    ):
        return 0
    return max(
        0, strict["comparison"]["mismatches"] - native["comparison"]["mismatches"]
    )


def _reference(record: dict, native: dict) -> str | None:
    """A matching profile alone does not prove that the source check ran the same input."""
    if native and (inputs := _inputs(record)) and inputs == _inputs(native):
        return native.get("outcome")
    return None


def _source_key(identity: str) -> str:
    if "|opencl|strict|translated|" in identity:
        case = identity.partition("|")[0]
        return f"{case}|metal|metal|strict|reference|vulkan1.1|metal-apple"
    # These translations use the same Linux HLSL compile-only references as the scoreboard.
    return identity.replace(
        "|wgsl|strict|translated|", "|hlsl|strict|translated|"
    ).replace("|translated|", "|reference|")


def _compiler_pair(identity: str, record: dict, native: dict) -> bool:
    """Require the original and the supplemental compiler to agree on one case and input."""
    from tests.conformance import opencl, wgsl

    case = record.get("case")
    target = record.get("target")
    if target == "opencl":
        checker, source, reference = opencl, "metal", "preserved"
    else:
        checker, source, reference = wgsl, "hlsl", "compiled-only"
    if not (
        identity
        == f"{case}|{source}|{target}|strict|translated|vulkan1.1|compile-only@linux"
        and record.get("outcome") in ("invalid", "compiled-only")
        and record["outcome"] == checker.outcome(case, record.get("validation"))
        and _reference(record, native) == reference
        and isinstance(record.get("readings"), dict)
        and record["readings"]
        and record["readings"] == native.get("readings")
        and record.get("rule") == native.get("rule")
        and record.get("rule")
    ):
        return False
    for row in ((native, record) if checker is wgsl else (record,)):
        if row.get("host") != "Linux" or any(
            field in row
            for field in (
                "execution",
                "comparison",
                "outputSHA256",
                "numericalMatch",
                "inputUnchanged",
                "outputGuardIntact",
            )
        ):
            return False
    if not (
        isinstance(record.get("translation"), dict)
        and record["translation"].get("status") == "translated"
        and isinstance(record.get("artifactSHA256"), str)
        and re.fullmatch("[a-f0-9]{64}", record["artifactSHA256"])
    ):
        return False
    try:
        check_result(native)
    except ValueError:
        return False
    if checker is opencl:
        # The original runs on Apple. Require the same dispatch option at translation time.
        return (
            native.get("host") == "Darwin"
            and native.get("runtime") == "metal-apple"
            and native["comparison"]["n"] == opencl.HALF_CASES[case]
            and native["readings"] == {"spec": True}
            and record["artifactSHA256"] != native["artifactSHA256"]
            and record["translation"].get("sourceOptions") == {
                "threadgroup_size": [64, 1, 1]
            }
        )
    command = native["validation"][0]["command"]
    return (
        Path(command[0]).name == "dxc"
        and command[2:9] == ["-T", "cs_6_6", "-E", "main", "-HV", "2021", "-Fo"]
        and command[10:] == ["-Gis"]
    )


def _case(
    case: str,
    failures: dict[str, str],
    items: set[str],
    records: dict[str, dict],
    heldout: int,
    repository: str,
    *,
    separate: bool = False,
) -> Finding:
    groups = defaultdict(set)
    profiles = defaultdict(set)
    details = {}
    same_failure = False
    additional = {}
    urgent = False
    direct_evidence = False
    for identity, outcome in sorted(failures.items()):
        _, source, target, config, _, environment, runtime = identity.split("|")
        profiles[target, runtime, environment].add(config)
        record = records.get(identity, {})
        native = records.get(_source_key(identity), {})
        reference = _reference(record, native)
        groups[(target, outcome, runtime, reference or "—")].add(config)
        same_failure |= reference == outcome
        urgent |= outcome in _SERIOUS and reference != outcome
        if not native or reference == "preserved":
            direct_evidence |= _measured_failure(outcome, record)
        if config == "strict" and reference == outcome == "diverged":
            relaxed = records.get(
                identity.replace("|strict|translated|", "|relaxed|translated|"), {}
            )
            extra = _additional_mismatches(record, relaxed, native)
            if extra:
                additional[target, runtime, environment] = (
                    f"On {text.code(runtime)}, strict and relaxed translations produced identical output"
                    f" with at least {extra} additional mismatches. The strict source reported"
                    f" {text.code(text.short(_detail(native), 350))}"
                )
        detail = _detail(record)
        if separate and outcome == "diverged" and not detail:
            counts = record["comparison"]
            detail = f"{counts['mismatches']} of {counts['n']} comparisons differ."
        if detail:
            details.setdefault(
                (target, outcome),
                f"{text.name(target)} on {text.code(runtime)} ({config}) reported {text.code(text.short(detail, 350))}",
            )
    language = _LANGUAGES.get(source, source)
    targets = sorted({target for target, *_ in groups})
    rows = [
        "| Target | Result | Runtime | Compiler settings | Source check |",
        "| --- | --- | --- | --- | --- |",
    ]
    for (target, outcome, runtime, reference), configs in sorted(groups.items()):
        rows.append(
            f"| {text.name(target)} | {_MEANING[outcome]} | {text.code(runtime)} | {', '.join(sorted(configs))} | {reference} |"
        )
    if same_failure:
        rows += [
            "",
            "The source also failed on the same runtime. Check the source rule and driver before changing the translation.",
        ]
    if details:
        rows += ["", *text.bullets([*additional.values(), *details.values()])]
    key = (
        make_key("conformance", case, targets[0])
        if separate
        else make_key("conformance", case)
    )
    verdict = (
        "changes meaning"
        if "diverged" in failures.values() and not same_failure
        else "fails conformance"
    )
    return Finding(
        key,
        text.short(
            f"{text.name(language)} case `{case}` {verdict} in {text.names(text.name(t) for t in targets)}"
        ),
        text.body(
            [MARKER.format(key), items_marker(items)],
            [
                [
                    f"The conformance checks for `{case}` from {text.name(language)} found the following failures."
                    " The source column shows the result without translation when that check ran.",
                ],
                rows,
                _reproduce(case, profiles, heldout, set(additional)),
                [
                    "### Where to look",
                    "",
                    *text.paths(
                        importers=[language] if language in text.IMPORTERS else (),
                        generators=targets,
                    ),
                    "- The CrossGL translator in `crosstl/translator`",
                    "- The source rule and expected values in `tests/conformance/cases.py`",
                    f"- [Conformance runs on main](https://github.com/{repository}/actions/workflows/conformance.yml?query=branch%3Amain)",
                ],
                [
                    "### Done when",
                    "",
                    "Each check passes again. Preserve working translations and use a typed diagnostic when a target"
                    " cannot express a new case. Record improvements in `tests/conformance/scoreboards`."
                    " For a driver limitation, document the evidence here so a maintainer can add `limitation`.",
                ],
            ],
            repository,
            "the affected cells pass again",
        ),
        (
            LABEL,
            "bug",
            "conformance",
            *dict.fromkeys(text.backend_label(t) for t in [language, *targets]),
            "area:codegen",
            f"priority:{'high' if urgent else 'medium'}",
            "effort:medium",
            "help wanted",
        ),
        parent="conformance",
        milestone=MILESTONE,
        weight=len(failures),
        direct_evidence=bool(additional) or (direct_evidence and not same_failure),
    )


def _measurement(
    identity: str, record: dict, expected: dict, generated: int, observed: set[str]
) -> tuple[str, str]:
    """Match the old cell and the measured program separately, including new cases outside the board."""
    family = f"{generated}/" if _GENERATED.fullmatch(record["case"]) else ""
    item = f"run/{family}{identity}"
    outcome = record["outcome"]
    inputs = _inputs(record)
    if not inputs:
        return item, outcome
    if not expected or inputs == _inputs(expected):
        if expected and outcome == "observed" and expected.get("outcome") != outcome:
            from tests.conformance import scoreboard

            # A negative control can demonstrate a repaired buffer guard.
            # Dropping a required numerical check cannot demonstrate recovery.
            if not scoreboard.improves(identity, expected.get("outcome"), outcome):
                return item, outcome
        # Earlier reports used a cell marker without an input hash.
        observed.update((identity, item))
        if outcome == "refused" and expected.get("outcome") in _ACCEPTED:
            outcome = "regressed"

    item += "/" + text.digest(*inputs)
    observed.add(item)
    # A scoreboard change alone cannot restore a previously accepted translation.
    if outcome in _ACCEPTED or outcome == "regressed":
        observed.add("support/" + item)
    if outcome == "regressed":
        item = "support/" + item
    return item, outcome


def remaining_inputs(body: str, pending: frozenset[str]) -> str | None:
    """Two inputs for the same cell cannot both appear in one results file."""

    def cells(items: frozenset[str]) -> set[str]:
        # The marker may also include the family size, input hash or support prefix.
        return {
            part for item in items for part in item.split("/") if "|translated|" in part
        }

    previous = items_of(body)
    if not cells(previous - pending) & cells(pending):
        return None
    marker = items_marker(previous)
    if body.count(marker) != 1:
        return None
    remaining = items_marker(pending)
    note = (
        "A later run cleared some of the failures below. Other inputs for the same case"
        " still need verification."
    )
    if note not in body:
        remaining += "\n\n" + note
    updated = body.replace(marker, remaining, 1)
    return updated if len(updated) <= text.BODY_LIMIT else None


@dataclass(frozen=True)
class _Cases(Scan):
    separate: list[tuple[Finding, Finding]] = field(kw_only=True)

    def findings_for(self, managed: dict[str, Issue]) -> list[Finding]:
        """A limitation applies to exactly the driver failure a maintainer reviewed."""
        findings = list(self.findings)
        for driver, regression in self.separate:
            old = managed.get(driver.key)
            if (
                old
                and old.state == "closed"
                and old.reason == "not_planned"
                and LIMITATION in old.labels
                and LABEL in old.labels
                and old.title == driver.title
                and old.body.replace("\r\n", "\n") == driver.body
            ):
                findings.append(regression)
        return findings


def _matches_baseline(
    identity: str, row: dict, expected: dict, records: dict[str, dict]
) -> bool:
    driver = row["outcome"] == "driver-rejected"
    if expected:
        baseline = "driver-rejected" if driver else "preserved"
        return expected.get("outcome") == baseline and _inputs(row) == _inputs(expected)
    # Unsupported GLSL extensions can keep both the source and translation off
    # the board. The runner checks the original once in strict mode for both.
    if not driver or row["target"] != "glsl":
        return False
    key = identity.replace(f"|{row['config']}|translated|", "|strict|reference|")
    native = records.get(key, {})
    return (
        _reference(row, native) == "driver-rejected"
        and all(
            row.get(k) and row[k] == native.get(k) for k in ("host", "rule", "readings")
        )
        and confirmed_driver_reference(native)
    )


def _separate_targets(case, verified, records, heldout, repository):
    drivers = {
        k: "driver-rejected"
        for k in verified
        if records[k]["outcome"] == "driver-rejected"
    }
    if not drivers or len(drivers) == len(verified):
        return
    # Different platforms sometimes check different source files under one case name.
    rows = (records[k] for k in drivers)
    routes = {(r["language"], r["target"], r["runtime"], _inputs(r)) for r in rows}
    if len(routes) != 1:
        return
    ((language, target, runtime, inputs),) = routes
    driver = _case(
        case, drivers, {verified[k] for k in drivers}, records, heldout, repository
    )
    by_target = defaultdict(dict)
    for identity in verified.keys() - drivers.keys():
        row = records[identity]
        native = records.get(identity.replace("|translated|", "|reference|"))
        if native and _reference(row, native) != "preserved":
            continue
        if (
            row["target"] != target
            and row["runtime"] != runtime
            and row["language"] == language
            and _inputs(row) == inputs
        ):
            by_target[row["target"]][identity] = row["outcome"]
    for name in sorted(by_target):
        failures = by_target[name]
        # A refusal or another failure is not a successful readback of these cells.
        items = {"preserved/" + verified[k] for k in failures}
        yield driver, _case(
            case, failures, items, records, heldout, repository, separate=True
        )


def scan(
    cells: dict[str, dict],
    repository: str,
    *,
    records: dict[str, dict] | None = None,
    commit: str = "",
) -> list[Scan]:
    # A local scoreboard-only scan is explicit. In a live scan the board is an expectation, never evidence.
    identities = cells.keys() if records is None else records.keys()
    records = records or {}
    found = defaultdict(dict)
    verified = defaultdict(dict)
    items = defaultdict(set)
    observed = set()
    generated = _heldout(records)
    baseline = _heldout(cells)
    scope = defaultdict(set)
    for identity in cells.keys() | records.keys():
        case, _, _, _, route, _, _ = identity.split("|")
        if route == "translated":
            scope[case].add(identity)
    for identity in sorted(identities):
        case, _, target, _, route, _, runtime = identity.split("|")
        if route != "translated":
            continue
        if target in ("wgsl", "opencl") and not _compiler_pair(
            identity, records.get(identity, {}), records.get(_source_key(identity), {})
        ):
            continue
        expected = cells.get(identity, {})
        outcome = records.get(identity, expected)["outcome"]
        if outcome not in _FINE and outcome not in _MEANING:
            continue  # An unavailable runtime or broken harness says nothing about the translation.
        if outcome == "compiled-only" and not runtime.startswith("compile-only@"):
            continue
        if outcome == "worker-error":
            # If a runtime container fails to start, its whole batch has no individual results.
            process = records.get(identity, {}).get("execution", {}).get("process", {})
            if "batch" in process and process.get("returncode") is None:
                continue
        if identity in records:
            row = records[identity]
            item, outcome = _measurement(identity, row, expected, generated, observed)
            if outcome == "preserved" and confirmed_translation(row):
                observed.add("preserved/" + item)
            elif (
                outcome in {"driver-rejected", "invalid", "diverged"}
                and _inputs(row)
                and _matches_baseline(identity, row, expected, records)
                and confirmed_translation(row)
            ):
                verified[case][identity] = item
        else:
            item = identity
            observed.add(item)
        if outcome in _FINE:
            continue
        found[case][identity] = outcome
        items[case].add(item)

    # A legacy case marker does not name the failing profile. Every expected cell must be accounted for.
    observed.update(case for case, keys in scope.items() if keys <= observed)
    findings = []
    separate = []
    for case, failures in sorted(found.items()):
        heldout = generated if failures.keys() & records.keys() else baseline
        findings.append(
            _case(case, failures, items[case], records, heldout, repository)
        )
        separate.extend(
            _separate_targets(case, verified[case], records, heldout, repository)
        )
    if findings:
        findings.append(
            _tracking(found, records, repository, set().union(*items.values()))
        )
    return [
        _Cases(
            "conformance",
            findings,
            ("conformance", "conformance/") if observed else (),
            "The conformance checks no longer report these failures, so the issue is closed.",
            commit=commit,
            observed=frozenset(observed),
            separate=separate,
        )
    ]


def _summary(cases: dict[str, dict], records: dict[str, dict]) -> list[str]:
    """Show failures even if the filing budget defers every individual issue."""
    groups = defaultdict(set)
    for case, failures in cases.items():
        for identity, outcome in failures.items():
            _, source, target, config, _, environment, runtime = identity.split("|")
            native = records.get(_source_key(identity), {})
            reference = _reference(records.get(identity, {}), native)
            if reference not in _MEANING and reference not in _FINE:
                reference = "—"
            groups[case, source, target, runtime, environment, outcome, reference].add(
                config
            )

    lines = [
        "| Case | Source → target | Runtime | Environment | Settings | Result | Source check |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, configs in sorted(groups.items())[: text.LISTED]:
        case, source, target, runtime, environment, outcome, reference = key
        language = _LANGUAGES.get(source, source)
        lines.append(
            f"| {text.code(case)} | {text.name(language)} → {text.name(target)} | {text.code(runtime)}"
            f" | {text.code(environment)} | {', '.join(sorted(configs))} | {outcome} | {reference} |"
        )
    if len(groups) > text.LISTED:
        lines += ["", f"{len(groups) - text.LISTED} more rows omitted."]
    return lines


def _tracking(
    cases: dict[str, dict], records: dict[str, dict], repository: str, items: set[str]
) -> Finding:
    return Finding(
        "conformance",
        "Every conformance case keeps its meaning in every target",
        text.body(
            [MARKER.format("conformance"), items_marker(items)],
            [
                [
                    "The conformance suite runs small programs with known results before and after translation, on"
                    " software and hardware runtimes. The tracker checks the committed scoreboards and the translated"
                    " results from the latest run on `main`, including cases outside the scoreboards."
                    " A case can appear here before its individual issue is filed."
                    " A dash means there is no matching source result for those settings and inputs.",
                ],
                _summary(cases, records),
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
        weight=len(cases),
        structural=True,
    )
