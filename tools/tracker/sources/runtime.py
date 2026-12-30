"""Track execution faults after a successful native probe, separately from compiler verdicts."""

from __future__ import annotations

import re
import shlex
from collections import defaultdict

from tools.coverage import execution, opencl_compute
from tools.coverage.report import independently_unrun, successful_executions

from .. import coverage_revisions, text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key


def _finding(
    row: dict,
    runtime: str,
    failures: dict[str, tuple[dict, str]],
    key: str,
    repository: str,
    commit: str,
) -> Finding:
    first, _ = failures[min(failures)]
    name = shlex.quote(first["name"])
    if "source" in row:
        source, target = row["source"], row["target"]
        route = f"{text.name(source)} to {text.name(target)}"
        options = (
            f"--backend {target} --pairs published/coverage.json --runtimes {runtime}"
        )
        setup = (
            "Copy `coverage.json` and the full `features/` directory, including `features/pairs/`, from this"
            " measurement into `published/`. Install the native compilers and the named runtime."
        )
    else:
        target, direction = row["language"], row["direction"]
        route = f"{text.name(target)} {direction}"
        options = f"--backend {target} --direction {direction} --runtimes {runtime}"
        setup = "Install the native compiler and the named runtime."
    command = (
        f"python -m tools.coverage run {options} --feature {name}"
        " --execute --keep probes --output replay.json"
    )
    details = [
        reason.partition("\n")[2]
        for reason in first.get("unrun", [])
        if reason.startswith(f"on {runtime}, ")
    ]
    diagnostic = text.short(next(filter(None, details), ""), 400)
    return Finding(
        key,
        text.short(f"{route} translations fail to execute on {runtime}"),
        text.body(
            [MARKER.format(key), items_marker(failures)],
            [
                [
                    f"The native probe ran on {text.code(runtime)}. The translation passed validation"
                    " but failed during execution. Check the shader, driver and execution harness.",
                ],
                text.bullets(
                    f"{text.code(item)} reported {text.code(status)}"
                    for item, (_, status) in sorted(failures.items())
                ),
                *([[text.code(diagnostic)]] if diagnostic else []),
                [
                    "### Reproduce",
                    "",
                    f"Check out {text.code(commit)}. {setup}",
                    "",
                    text.fence(command),
                ],
            ],
            repository,
            "every affected translation runs successfully on the same runtime",
        ),
        (
            LABEL,
            "bug",
            text.backend_label(target),
            "area:frontend" if row.get("direction") == "input" else "area:codegen",
            "priority:high",
            "effort:medium",
        ),
        milestone="Same results",
        weight=len(failures),
    )


# PoCL reports a raw driver exception after dispatch. These messages come
# from the worker's preflight checks and incomplete readbacks instead.
_POCL_CHECKS = (
    "native ",
    "its native ",
    "the native ",
    "the translation ",
    "no native ",
    "no PoCL ",
    "no result from the OpenCL worker",
    "cannot verify ",
    "requires ",
    "device lacks ",
    "unverified ",
    "incomplete ",
)


def _consistent_failure(feature: dict, runtime: str, status: str) -> bool:
    """A typed failure asserts the reference ran. Its device log must agree."""
    reasons = feature.get("unrun", [])
    if (
        feature.get("validation_timeout")
        or not isinstance(reasons, list)
        or not all(isinstance(reason, str) for reason in reasons)
    ):
        return False
    # Keep legacy typed-only records. Never infer a failure from diagnostics,
    # including quoted output below the first line or another device's reason.
    prefix = f"on {runtime},"
    headers = {
        reason[len(prefix) :].partition("\n")[0].strip()
        for reason in reasons
        if reason.startswith(prefix)
    }
    if headers <= {status, f"the translation did not run ({status})"}:
        return True
    if (
        status == "runtime-error"
        and runtime.rsplit("-to-", 1)[-1] == opencl_compute.RUNTIME
        and len(headers) == 1
    ):
        (message,) = headers
        return bool(
            message
            and message not in execution.RUNTIME_FAILURES
            and not message.startswith(_POCL_CHECKS)
        )
    return False


def _scans(row: dict, repository: str, commit: str):
    """Observe each direction, runtime and feature independently, including after a partial rerun."""
    if row.get("executes") is not True or type(row.get("executed")) is not int:
        return
    route = (
        ("pair", row["source"], row["target"])
        if "source" in row
        else ("row", row["language"], row["direction"])
    )
    observed = defaultdict(set)
    failed = defaultdict(dict)
    totals = row.get("executions") or {}
    if not isinstance(totals, dict) or row["executed"] < 0:
        return
    for feature, runtime in successful_executions(row):
        observed[runtime].add(f"{feature['category']}/{feature['name']}")
    other_device = independently_unrun(row)
    for feature in row.get("features", []):
        if not feature.get("runtime_failures") or (
            feature.get("outcome") != "supported"
            and (feature["category"], feature["name"]) not in other_device
        ):
            continue
        item = f"{feature['category']}/{feature['name']}"
        names = feature.get("runtime", "")
        if not isinstance(names, str):
            continue
        ran = {s.strip() for s in names.split(",")} - {""}
        errors = feature.get("runtime_failures", {})
        if not isinstance(errors, dict):
            continue
        for runtime, status in errors.items():
            if (
                runtime not in ran
                and isinstance(runtime, str)
                and isinstance(status, str)
                and status in execution.RUNTIME_FAILURES
                and _consistent_failure(feature, runtime, status)
            ):
                observed[runtime].add(item)
                failed[runtime][item] = (feature, status)
    for runtime, items in sorted(observed.items()):
        if not re.fullmatch("[a-z][a-z0-9-]*", runtime):
            continue
        key = make_key("runtime", *route, runtime)
        findings = []
        if failures := failed.get(runtime):
            findings.append(_finding(row, runtime, failures, key, repository, commit))
        yield Scan(
            "native execution",
            findings,
            (key,),
            "The affected translations ran successfully on the same runtime.",
            commit=commit,
            observed=frozenset(items),
        )


def scan(report: dict, repository: str, *, published: bool = False) -> list[Scan]:
    """Published reports have independent revisions verified together by the daily tracker."""
    scans = []
    for section, commit in coverage_revisions.sections(report, published=published):
        for row in report.get(section, []):
            scans.extend(_scans(row, repository, commit))
    return scans
