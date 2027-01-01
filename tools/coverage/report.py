"""The ``coverage.json`` report and its plain-text summary.

In memory every backend lists its features as dictionaries. ``coverage.json`` stores them as rows instead: a backend's
``columns`` names the fields of each row, and its ``details`` lists each diagnostic once, so the ``detail`` field
holds an index into it. :func:`loads` and :func:`dumps` convert between the two forms.

The coverage branch splits the report further, so that no published file reaches a megabyte (ADR 0003):
:func:`site` leaves each backend's score and counts in ``coverage.json`` and moves its rows to the file named by its
``file`` field, ``features/<language>-<direction>.json``. :func:`load` reads either layout.

A feature that ran on a runtime names it in its ``runtime`` field. Rows and matrix cells count probes per runtime in
``executions``. A supported compute probe that a runtime did not run, or ran without a verdict, lists the reasons in
``unrun``, each starting with ``on <runtime>``. A timeout or runtime error executing a translation whose native
probe ran successfully also records that runtime and status in ``runtime_failures``. A report written with ``--execution-only`` (``"execution_only": true``) measures rows that another
report measures in full, only to run their probes on another runtime, as the Windows job runs the HLSL probes on
Direct3D 12 WARP. :func:`merge` keeps the full report's verdicts and adds the execution verdicts of such a report to
them (:func:`_with_executions`). When a probe fails on one or more of several runtimes,
``runtime_verdicts`` records each runtime's diagnostic or explicit success. A device in ``withheld`` verified
the reference but withheld the unsafe translation. Only actual comparisons contribute to execution totals.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from . import (
    execution,
    ir,
    linking,
    lowering,
    slang_dst,
    spirv_fallback,
    upstream,
    validators,
    wgsl_samples,
)
from .features import metal
from .model import DIRECTIONS, OUTCOMES, PAIR, Result, Score
from .optix import fingerprint as optix_fingerprint
from .optix import include as optix_include

# 3: the coverage branch stores each backend's feature rows in its own file.
SCHEMA = 3
# The fields of a feature row in the order coverage.json stores them; any other field follows in sorted order.
COLUMNS = ("name", "category", "group", "outcome", "detail")
# The only names a ``file`` field may hold, so that loading a report never reads outside its directory.
FEATURE_FILE = re.compile(r"features/[a-z0-9]+-[a-z]+\.json")
# Likewise for a translation matrix cell (:mod:`.pairs`), whose features are in ``features/pairs/<source>-to-<target>``.
CELL_FILE = re.compile(r"features/pairs/[a-z0-9]+-to-[a-z0-9]+\.json")
# Directions without a score, and why; the report lists them so a reader can tell "not measured" from 0 %. Their rows
# have ``offered`` false, the name coverage.json has always used for a row without features.
NOT_MEASURED: dict[tuple[str, str], str] = {}


def _commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _crosstl_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("crosstl")
    except PackageNotFoundError:
        return ""


def _sources(languages: list[str]) -> dict[str, dict[str, str]]:
    sources = {
        language: {
            "repository": s.repository,
            "commit": s.commit,
            "path": s.path,
            "describes": s.describes,
        }
        for language, s in sorted(upstream.SOURCES.items())
        if language.split("-")[0] in languages
    }
    if "metal" in languages:
        sources["metal"] = metal.source(metal.LIST.read_text())
    return dict(sorted(sources.items()))


def _execution(
    executes: bool, group: list[Result], execute: bool, links: bool = False
) -> dict:
    """What a row or a cell records about running its probes.

    ``executes`` says whether the conformance harness can run the row's language, or the cell's probes and translations
    (:func:`.execution.runs_pair`), or those of its language constructs (:func:`.execution.stands_in`), at all; a row
    without a runtime is compile-only. ``executed`` counts the probes that ran, 0 included, once ``execute`` asked for
    them to run, and ``runtime`` names the runtimes they ran on. ``links`` says whether :mod:`.linking` links the row's
    probes; ``linked`` then counts those it linked, 0 included once ``execute`` asked for it, and ``linker`` names the
    contexts.
    """
    runtimes = Counter(r.runtime for r in group if r.runtime)
    executed = sum(runtimes.values())
    # The probes :mod:`.linking` linked in an OpenGL or OpenGL ES context, counted like the executed ones.
    linkers = Counter(r.linked for r in group if r.linked)
    return {
        "executes": executes,
        **({"executed": executed} if executed or (execute and executes) else {}),
        **({"runtime": ", ".join(sorted(runtimes))} if runtimes else {}),
        **({"executions": dict(sorted(runtimes.items()))} if runtimes else {}),
        **({"linked": sum(linkers.values())} if linkers or (execute and links) else {}),
        **({"linker": ", ".join(sorted(linkers))} if linkers else {}),
    }


def _score(group: list[Result]) -> dict:
    score = Score()
    for item in group:
        score.add(item.outcome)
    return {
        "score": None if score.percent is None else round(score.percent, 1),
        "counts": score.counts,
    }


def _sample_draw_interrupted(entry: dict, feature: dict) -> bool:
    """A WGSL sampling draw may stop after both original programs passed."""
    reasons = feature.get("unrun")
    return (
        entry.get("language") == "wgsl"
        and not entry.get("source")
        and not entry.get("target")
        and entry.get("direction") in DIRECTIONS
        and feature.get("outcome") == "supported"
        and feature.get("category") == "function"
        and feature.get("name") in wgsl_samples.PROBES
        and not feature.get("detail")
        and not feature.get("validation_target")
        and not feature.get("withheld")
        and isinstance(reasons, list)
        and len(reasons) == 1
        and isinstance(reasons[0], str)
        and reasons[0].startswith(
            f"could not verify native {wgsl_samples.LABEL} draw: "
        )
    )


def timed_out(entry: dict, feature: dict) -> str:
    """Return the interrupted checker only when its typed timeout fits the probe."""
    tool = feature.get("validation_timeout")
    # A WGSL result keeps Naga as the family checker even when Tint timed out.
    family = validators.TOOLS.get(entry.get("target") or entry.get("language"))
    if (
        tool
        and (tool == family or (family == "naga" and tool == "tint"))
        and feature.get("validator", entry.get("validator", family)) == family
        and (
            feature.get("outcome") in ("untested", "wrong")
            or _sample_draw_interrupted(entry, feature)
        )
        and not any(
            feature.get(key)
            for key in ("runtime", "runtime_failures", "linked", "rejected")
        )
    ):
        return tool
    return ""


def _validation_target(result: Result) -> str:
    """The compiler target of the validated probe, independent of its runtime."""
    feature = result.feature
    if (
        (result.into or feature.language) == "wgsl"
        and result.validator == "naga"
        and result.outcome == "supported"
        and result.tint_checked
        and not result.validation_timeout
    ):
        return "tint"
    if result.into or result.direction not in DIRECTIONS:
        return ""
    if (
        feature.language == "slang"
        and result.validator == "slangc"
        and result.outcome == "supported"
        and feature.target in validators.SLANG_SOURCE_TARGETS
    ):
        return feature.target
    # The preview is a different executable. Both DXC versions use the same
    # family name in the row counts and compiler timeout field.
    if (
        feature.language == "hlsl"
        and feature.target == validators.HLSL_PREVIEW
        and feature.category in ("function", "method")
        and (
            (result.outcome == "supported" and result.validator == "dxc")
            or (
                result.outcome in ("untested", "wrong")
                and result.validation_timeout == "dxc"
                and result.validator in ("", "dxc")
            )
        )
    ):
        return feature.target
    return ""


def _verdict(result: Result) -> dict:
    """Evidence for this feature, kept separately from the row or cell totals."""
    language = result.into or result.feature.language
    return {
        "name": result.feature.name,
        "category": result.feature.category,
        "outcome": result.outcome,
        **(
            {"validation_timeout": result.validation_timeout}
            if result.validation_timeout
            else {}
        ),
        **({"rust_profile": result.rust_profile} if result.rust_profile else {}),
        **(
            {"validation_target": target}
            if (target := _validation_target(result))
            else {}
        ),
        **(
            {"reference_compiler": slang_dst.COMPILERS}
            if slang_dst.accepts(result)
            and (
                "vulkan-lavapipe" in (result.runtime, *result.runtime_failures)
                or result.unrun.startswith("on vulkan-lavapipe, its native probe ")
            )
            else {}
        ),
        **(
            {"validator": result.validator}
            if result.validator and result.validator != validators.TOOLS.get(language)
            else {}
        ),
        **({"linked": result.linked} if result.linked else {}),
        **({"detail": result.detail} if result.detail else {}),
        **({"runtime": result.runtime} if result.runtime else {}),
        **({"withheld": [result.withheld]} if result.withheld else {}),
        # A WARP-only replay never requested a Vulkan draw. Keep its absence
        # out of merged evidence from a separately measured Vulkan row.
        **(
            {"unrun": [result.unrun]}
            if result.unrun and result.unrun != execution.vulkan_draws.NOT_SELECTED
            else {}
        ),
        **(
            {"runtime_failures": result.runtime_failures}
            if result.runtime_failures
            else {}
        ),
    }


def _pairs(
    results: list[Result], cells: list[tuple[str, str]], execute: bool
) -> list[dict]:
    """The translation matrix cells ``cells`` as ``results`` measured them, in ``(source, target)`` order, each scored
    as a row is; a cell without a result is listed with no score."""
    grouped: dict[tuple[str, str], list[Result]] = {cell: [] for cell in cells}
    for result in results:
        if result.direction == PAIR:
            grouped.setdefault((result.feature.language, result.into), []).append(
                result
            )
    measured = []
    for (source, target), group in sorted(grouped.items()):
        group.sort(key=lambda r: r.feature.key)
        verdicts = []
        # Keep up to two small probes per cell. A broken compiler must not
        # copy an entire backend's source corpus into the published matrix.
        remaining = 2
        for result in group:
            verdict = _verdict(result)
            if remaining and result.rejected and result.outcome == "wrong":
                verdict["rejected"] = result.rejected
                remaining -= 1
            verdicts.append(verdict)
        measured.append(
            {
                "source": source,
                "target": target,
                "validator": validators.TOOLS[target],
                **_execution(
                    execution.runs_pair(source, target)
                    or (source, target) in execution.DIRECT_PAIRS
                    or execution.stands_in(source, target)
                    or execution.webgl_pairs.supports(source, target),
                    group,
                    execute,
                ),
                **_score(group),
                "features": verdicts,
            }
        )
    return measured


def build(
    results: list[Result],
    languages: list[str],
    directions: list[str],
    execute: bool = False,
    cells: list[tuple[str, str]] | None = None,
    execution_only: bool = False,
) -> dict:
    """Group ``results`` by language and direction and score each group.

    ``execute`` says that the executable probes of ``results`` were run, so a row records how many of them ran even
    when none did. With ``cells``, the report's ``pairs`` lists those cells of the translation matrix
    (:mod:`.pairs`), scored from the results of the pair direction. ``execution_only`` marks the report as one
    :func:`merge` reads only for its execution verdicts.
    """
    backends = []
    for language in languages:
        for direction in directions:
            if (language, direction) in NOT_MEASURED:
                backends.append(
                    {
                        "language": language,
                        "direction": direction,
                        "offered": False,
                        "reason": NOT_MEASURED[language, direction],
                    }
                )
                continue
            group = sorted(
                (
                    r
                    for r in results
                    if r.feature.language == language and r.direction == direction
                ),
                key=lambda r: r.feature.key,
            )
            if not group:
                continue
            retained = (
                spirv_fallback.retain(group)
                if (language, direction) == ("spirv", "input") and not execution_only
                else {}
            )
            backends.append(
                {
                    "language": language,
                    "direction": direction,
                    "offered": True,
                    "validator": validators.TOOLS[language],
                    **_execution(
                        execution.runs(language),
                        group,
                        execute,
                        links=language in linking.CONTEXTS,
                    ),
                    **_score(group),
                    "features": [
                        {
                            **_verdict(r),
                            "group": r.feature.group,
                            **(
                                {"native_spirv": retained[r.feature.key]}
                                if r.feature.key in retained
                                else {}
                            ),
                            **({"semantic": r.semantic} if r.semantic else {}),
                            **({"expressed": r.expressed} if r.expressed else {}),
                            **(
                                {"crossgl": r.feature.crossgl}
                                if r.feature.crossgl not in ("", r.feature.name)
                                else {}
                            ),
                        }
                        for r in group
                    ],
                }
            )
    expressiveness = ir.build(backends)
    if expressiveness:
        backends.append(expressiveness)
    tools = sorted(
        {validators.TOOLS[language] for language in languages}
        # A comparison can require additional reference compilers or SPIR-V tools.
        | execution.comparison_tools(results)
        | ({"spirv-as"} if "spirv" in languages else set())
        # WGSL is checked by naga and then by Tint.
        | ({"tint"} if "wgsl" in languages else set())
        # Slang source targets are checked by DXC or nvcc, including standalone Slang runs.
        | ({"dxc", "nvcc"} if "slang" in languages else set())
        # HLSL features that need shader model 6.10 are checked by DXC's Shader Model 6.10 preview.
        | ({"dxc-preview"} if "hlsl" in languages else set())
        | ({"spirv-dis"} if set(languages) & set(lowering.SPIRV_COMPILERS) else set())
        | execution.vulkan_draws.tools(results)
        # GLSL constructs use glslang. The rest use DXC or slangc.
        | (
            {"glslangValidator", "dxc", "slangc", "spirv-dis"}
            if "spirv" in languages and "input" in directions
            else set()
        )
    )
    versions = {tool: validators.version(tool) or None for tool in tools}
    if (
        any(r.feature.target == "optix" and r.validator for r in results)
        and optix_include()
    ):
        versions["optix-headers"] = "sha256:" + optix_fingerprint()
    return {
        "schema": SCHEMA,
        "commit": _commit(),
        "date": (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
        "crosstl": _crosstl_version(),
        "sources": _sources(languages),
        "validators": versions,
        "backends": backends,
        **({} if cells is None else {"pairs": _pairs(results, cells, execute)}),
        **({"execution_only": True} if execution_only else {}),
    }


def _runtimes(feature: dict) -> set[str]:
    """The runtimes a feature's probes ran on."""
    return {name.strip() for name in feature.get("runtime", "").split(",")} - {""}


def device_check(detail: str) -> tuple[str, str] | None:
    """The failed check and device in a raw diagnostic, including the original WebGPU wording."""
    if not isinstance(detail, str):
        return None
    first = detail.partition("\n")[0]
    match = re.match(
        r"on ([a-z][a-z0-9-]*)(?: as SPIR-V from [^,]+)?, the translation ", first
    )
    if not match:
        return None
    if linking.found(first):
        return "linked", match[1]
    if execution.found(first):
        return "runtime", match[1]
    return None


def _device_verdict(feature: dict, device: str, names: set[str]) -> dict | None:
    """Do not infer a second result from an older report with one aggregate failure."""
    if "runtime_verdicts" not in feature:
        if (
            len(names) > 1
            and feature["outcome"] == "wrong"
            and device_check(feature.get("detail")) != ("runtime", device)
        ):
            return None
        return feature
    verdicts = feature["runtime_verdicts"]
    if (
        feature["outcome"] != "wrong"
        or len(names) < 2
        or not isinstance(verdicts, dict)
        or verdicts.keys() != names
        or feature.get("detail") not in verdicts.values()
        or device_check(feature.get("detail")) is None
        or any(
            detail != "supported" and device_check(detail) != ("runtime", name)
            for name, detail in verdicts.items()
        )
    ):
        return None
    result = dict(feature)
    del result["runtime_verdicts"]
    if device in result.pop("withheld", ()):
        result.pop("runtime", None)
        result["withheld"] = [device]
    else:
        result["runtime"] = device
    if verdicts[device] == "supported":
        result["outcome"] = "supported"
        result.pop("detail", None)
    else:
        result["detail"] = verdicts[device]
    return result


def _withheld(feature: dict, devices: set[str]) -> set[str] | None:
    """Only an explicit native-only verdict can identify a failure outside the execution totals."""
    if "withheld" not in feature:
        return set()
    names = feature["withheld"]
    if (
        feature.get("outcome") != "wrong"
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
        or devices.intersection(names)
    ):
        return None
    single = not devices and len(names) == 1
    verdicts = feature.get("runtime_verdicts", {})
    if not isinstance(verdicts, dict):
        return None
    for device in names:
        detail = feature.get("detail") if single else verdicts.get(device)
        if device_check(detail) != ("runtime", device):
            return None
        reason = execution.failure(detail)
        header, _, message = detail.partition("\n")
        if (
            reason not in execution.WITHHELD
            or not header.endswith(f", the translation {reason}")
            or not message.strip()
        ):
            return None
    return set(names)


def execution_verdicts(
    row: dict, *, include_withheld=False
) -> Iterator[tuple[dict, str]]:
    """Comparisons consistent with the per-device totals. Issue grouping also needs verified withheld failures."""
    total = row.get("executed")
    # When no pair ran the producer omits the per-device counts entirely.
    counts = row.get("executions", {} if total == 0 else None)
    if (
        row.get("executes") is not True
        or type(total) is not int
        or total < 0
        or not isinstance(counts, dict)
    ):
        return
    measured = []
    pairs = 0
    named = Counter()
    for feature in row.get("features", []):
        names = feature.get("runtime", "")
        if not isinstance(names, str):
            return
        devices = {s.strip() for s in names.split(",")} - {""}
        if devices:
            pairs += 1
            named.update(devices)
        if devices or (include_withheld and "withheld" in feature):
            measured.append((feature, devices))
    # Older matrix reports contain a total but no per-feature evidence.
    if pairs != total:
        return
    declared = row.get("runtime", "")
    if not isinstance(declared, str):
        return
    devices_in_summary = {name.strip() for name in declared.split(",")}
    for feature, devices in measured:
        errors = feature.get("runtime_failures", {})
        unrun = feature.get("unrun", [])
        if (
            feature.get("outcome") not in ("supported", "wrong")
            or not isinstance(errors, dict)
            or not isinstance(unrun, list)
            or not all(isinstance(reason, str) for reason in unrun)
        ):
            continue
        withheld = _withheld(feature, devices)
        if withheld is None:
            continue
        names = devices | withheld
        for device in (names if include_withheld else devices) - errors.keys():
            count = counts.get(device, 0)
            if (
                re.fullmatch("[a-z][a-z0-9-]*", device)
                and (
                    device in withheld
                    or "runtime" not in row
                    or device in devices_in_summary
                )
                and type(count) is int
                and count == named[device]
                and not any(reason.startswith(f"on {device},") for reason in unrun)
            ):
                if verdict := _device_verdict(feature, device, names):
                    yield verdict, device


def execution_failures(row: dict) -> Iterator[tuple[dict, str]]:
    """Each failure whose diagnostic belongs to the same runtime."""
    for feature, device in execution_verdicts(row, include_withheld=True):
        if feature["outcome"] == "wrong" and device_check(feature.get("detail")) == (
            "runtime",
            device,
        ):
            yield feature, device


def independently_unrun(row: dict) -> set[tuple[str, str]]:
    """Only a confirmed device failure can coexist with a second runtime's unmeasured result."""
    if not any(
        f.get("outcome") == "wrong" and f.get("unrun") for f in row.get("features", ())
    ):
        return set()
    return {
        (f["category"], f["name"]) for f, _ in execution_failures(row) if f.get("unrun")
    }


def including_device_failures(row: dict) -> Iterator[dict]:
    """Additional verified causes of one gap, for issue grouping only."""
    if not row.get("features"):
        return
    yield from row["features"]
    primary = {
        (f["category"], f["name"]): f["detail"]
        for f in row["features"]
        if f.get("runtime_verdicts") and f.get("detail")
    }
    if primary:
        for feature, _ in execution_failures(row):
            name = feature["category"], feature["name"]
            if name in primary and feature["detail"] != primary[name]:
                yield feature


def successful_executions(row: dict) -> Iterator[tuple[dict, str]]:
    """Features with a successful verdict on a runtime."""
    for feature, device in execution_verdicts(row):
        if feature["outcome"] == "supported":
            yield feature, device


def link_verdicts(row: dict) -> Iterator[tuple[dict, str]]:
    """Driver checks with a verdict, including rejected translations, consistent with the linked total."""
    total, contexts = row.get("linked"), row.get("linker")
    if type(total) is not int or total <= 0 or not isinstance(contexts, str):
        return
    measured = [f for f in row.get("features", []) if f.get("linked")]
    if len(measured) != total:
        return
    declared = {name.strip() for name in contexts.split(",")}
    for feature in measured:
        context = feature["linked"]
        unrun = feature.get("unrun", [])
        if (
            feature.get("outcome") in ("supported", "wrong")
            and isinstance(context, str)
            and context in declared
            # The driver can link a compute probe whose subsequent execution has no verdict.
            and isinstance(unrun, list)
            and all(
                isinstance(reason, str)
                and not (
                    reason.startswith(f"on {context},")
                    and linking.missing_verdict(reason)
                )
                for reason in unrun
            )
        ):
            yield feature, context


def successful_links(row: dict) -> Iterator[tuple[dict, str]]:
    """Supported probes whose native and translated shaders both linked on the recorded context."""
    for feature, context in link_verdicts(row):
        if feature["outcome"] == "supported":
            yield feature, context


def _device_evidence(row: dict) -> dict[tuple[str, str], dict[str, str]]:
    """A pass needs a counted comparison. A verified withheld defect remains a failure."""
    evidence: dict[tuple[str, str], dict[str, str]] = {}
    for feature, device in execution_verdicts(row, include_withheld=True):
        if feature["outcome"] == "supported":
            detail = "supported"
        elif device_check(detail := feature.get("detail")) != ("runtime", device):
            continue
        evidence.setdefault((feature["category"], feature["name"]), {})[device] = detail
    return evidence


def _with_executions(row: dict, extra: dict) -> dict:
    """``row`` with the execution verdicts of ``extra``, an execution-only report's measurement of the same row.

    ``row`` keeps its static verdicts. A verified native dispatch can prove a barrier failure even when
    dispatching the translation would be unsafe. Record that failure separately from execution totals.
    A probe that ran for ``extra`` records that runtime too, unless ``row`` found it refused, wrong without running it,
    or untested; one ``row`` found supported becomes wrong, with ``extra``'s diagnostic, when it diverged there. One
    ``row`` found supported that ``extra``'s runtime did not run adds ``extra``'s reasons to its ``unrun``.
    """
    measured = {(f["category"], f["name"]): f for f in extra["features"]}
    original, added = _device_evidence(row), _device_evidence(extra)
    features = []
    for feature in row["features"]:
        key = feature["category"], feature["name"]
        other = measured.get(key, {})
        base, extra_runs = _runtimes(feature), _runtimes(other)
        withheld = original.get(key, {}).keys() - base
        extra_withheld = added.get(key, {}).keys() - extra_runs
        if "withheld" in other and not extra_withheld:
            features.append(feature)
            continue
        if (extra_runs or extra_withheld) and (
            feature["outcome"] == "supported" or base or withheld
        ):
            runs = base | extra_runs
            withheld |= extra_withheld
            if runs & withheld:
                features.append(feature)
                continue
            feature = dict(feature)
            if runs:
                feature["runtime"] = ", ".join(sorted(runs))
            if withheld:
                feature["withheld"] = sorted(withheld)
            if feature["outcome"] == "supported" and other["outcome"] == "wrong":
                feature.update(outcome="wrong", detail=other["detail"])
            if feature["outcome"] == "wrong" and len(runs | withheld) > 1:
                # The first failure remains the summary. A concurrent success needs
                # just as much evidence as an independent second failure.
                details = {**original.get(key, {}), **added.get(key, {})}
                if (
                    details.keys() == runs | withheld
                    and not (original.get(key, {}).keys() & added.get(key, {}).keys())
                    and feature.get("detail") in details.values()
                ):
                    feature["runtime_verdicts"] = details
        elif other.get("unrun") and (
            feature["outcome"] == "supported"
            or (
                key in original
                and feature["outcome"] == "wrong"
                and other["outcome"] == "supported"
            )
        ):
            feature = {**feature, "unrun": [*feature.get("unrun", []), *other["unrun"]]}
            if other.get("runtime_failures") and other["outcome"] == "supported":
                feature["runtime_failures"] = {
                    **feature.get("runtime_failures", {}),
                    **other["runtime_failures"],
                }
        features.append(feature)
    score = Score()
    for feature in features:
        score.add(feature["outcome"])
    counted = Counter(name for f in features for name in _runtimes(f))
    return {
        **row,
        "executed": sum(1 for f in features if _runtimes(f)),
        "runtime": ", ".join(sorted(counted)),
        "executions": dict(sorted(counted.items())),
        "score": None if score.percent is None else round(score.percent, 1),
        "counts": score.counts,
        "features": features,
    }


def merge(reports: list[dict]) -> dict:
    """One report from reports of separate runners, such as a Linux and a macOS job, with the IR row rebuilt.

    The runners must have measured the same commit; a language and direction, or a translation matrix cell, measured
    twice is an error, because the merged score would depend on which runner came last. An execution-only report only
    adds its execution verdicts to the rows another report measures (:func:`_with_executions`).
    """
    if not reports:
        raise ValueError("no reports to merge")
    commits = {r["commit"] for r in reports}
    if len(commits) > 1:
        raise ValueError(
            f"reports come from different commits: {', '.join(sorted(commits))}"
        )
    full = [r for r in reports if not r.get("execution_only")]
    if not full:
        raise ValueError("every report is execution-only")
    rows: dict[tuple[str, str], dict] = {}
    for report in full:
        for backend in report["backends"]:
            key = (backend["language"], backend["direction"])
            if backend["language"] == ir.LANGUAGE:
                continue
            if key in rows and rows[key]["offered"] and backend["offered"]:
                raise ValueError(
                    f"{key[0]} {key[1]} is measured by more than one report"
                )
            if key not in rows or backend["offered"]:
                rows[key] = backend
    for report in reports:
        if not report.get("execution_only"):
            continue
        for backend in report["backends"]:
            key = (backend["language"], backend["direction"])
            if backend["language"] == ir.LANGUAGE or not backend["offered"]:
                continue
            if key not in rows or not rows[key]["offered"]:
                raise ValueError(
                    f"{key[0]} {key[1]} has execution verdicts but no report measures it"
                )
            rows[key] = _with_executions(rows[key], backend)
    backends = [
        rows[key] for key in sorted(rows, key=lambda k: (k[0], DIRECTIONS.index(k[1])))
    ]
    expressiveness = ir.build(backends)
    if expressiveness:
        backends.append(expressiveness)
    merged = dict(full[0])
    merged["date"] = max(r["date"] for r in reports)
    merged["sources"] = dict(
        sorted({k: v for r in reports for k, v in r["sources"].items()}.items())
    )
    tools = sorted({tool for r in reports for tool in r["validators"]})
    # A full report names the tool version its verdicts come from.
    ordered = full + [r for r in reports if r.get("execution_only")]
    merged["validators"] = {
        tool: next(
            (r["validators"][tool] for r in ordered if r["validators"].get(tool)), None
        )
        for tool in tools
    }
    merged["backends"] = backends
    merged.pop("pairs", None)
    merged.pop("matrix", None)
    cells: dict[tuple[str, str], dict] = {}
    for report in reports:
        for cell in report.get("pairs", []):
            key = (cell["source"], cell["target"])
            if key in cells:
                raise ValueError(
                    f"{key[0]} to {key[1]} is measured by more than one report"
                )
            cells[key] = cell
    if any("pairs" in r for r in reports):
        merged["pairs"] = [cells[key] for key in sorted(cells)]
    return merged


def _rows(backend: dict) -> dict:
    features = backend["features"]
    fields = {name for feature in features for name in feature}
    columns = [c for c in COLUMNS if c in fields] + sorted(fields - set(COLUMNS))
    details = sorted({f["detail"] for f in features if f.get("detail")})
    index = {detail: number for number, detail in enumerate(details)}
    rows = [
        [index.get(f.get(c)) if c == "detail" else f.get(c) for c in columns]
        for f in features
    ]
    return {**backend, "columns": columns, "details": details, "features": rows}


def _features(backend: dict) -> dict:
    columns, details = backend["columns"], backend["details"]
    features = []
    for row in backend["features"]:
        feature = {c: v for c, v in zip(columns, row, strict=True) if v is not None}
        if "detail" in feature:
            feature["detail"] = details[feature["detail"]]
        features.append(feature)
    rest = {k: v for k, v in backend.items() if k not in ("columns", "details")}
    return {**rest, "features": features}


def _json(data: dict) -> str:
    return json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n"


def dumps(report: dict) -> str:
    """``report`` as the text of ``coverage.json``, with its features stored as rows."""
    stored = {
        **report,
        "backends": [_rows(b) if "features" in b else b for b in report["backends"]],
        **({"pairs": [_rows(c) for c in report["pairs"]]} if "pairs" in report else {}),
    }
    return _json(stored)


def cell_file(cell: dict) -> str:
    """The path, on the coverage branch, of the features of the translation matrix cell ``cell``."""
    return f"features/pairs/{cell['source']}-to-{cell['target']}.json"


def site(report: dict) -> dict[str, str]:
    """``report`` as the files of the coverage branch, by path: ``coverage.json`` without any feature rows, one
    ``features/<language>-<direction>.json`` with the rows of each backend that has features, and one
    :func:`cell_file` with those of each cell of the translation matrix.
    """
    files = {}
    backends = []
    for backend in report["backends"]:
        if "features" not in backend:
            backends.append(backend)
            continue
        name = f"features/{backend['language']}-{backend['direction']}.json"
        if not FEATURE_FILE.fullmatch(name):
            raise ValueError(f"{name!r} is not the name of a feature file")
        stored = _rows(backend)
        files[name] = _json(
            {
                key: stored[key]
                for key in ("language", "direction", "columns", "details", "features")
            }
        )
        rest = {k: v for k, v in backend.items() if k != "features"}
        backends.append({**rest, "file": name})
    cells = []
    for cell in report.get("pairs", []):
        name = cell_file(cell)
        if not CELL_FILE.fullmatch(name):
            raise ValueError(f"{name!r} is not the name of a cell file")
        stored = _rows(cell)
        files[name] = _json(
            {
                key: stored[key]
                for key in ("source", "target", "columns", "details", "features")
            }
        )
        rest = {k: v for k, v in cell.items() if k != "features"}
        cells.append({**rest, "file": name})
    published = {**report, "backends": backends}
    if "pairs" in report:
        published["pairs"] = cells
    return {"coverage.json": _json(published), **files}


def _linked(
    entry: dict,
    directory: Path,
    pattern: re.Pattern = FEATURE_FILE,
    owners: tuple[str, str] = ("language", "direction"),
    *,
    expected_sha256: str | None = None,
) -> dict:
    """``entry``, a backend or a matrix cell, with the rows of the feature file it names, read from ``directory``.

    The file must match ``pattern`` and name the entry's ``owners`` fields as its own.
    """
    name = entry["file"]
    if not isinstance(name, str) or not pattern.fullmatch(name):
        raise ValueError(f"{name!r} is not the name of a feature file")
    base = directory.resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"{name} leads outside {directory}")
    raw = path.read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise ValueError(f"{name} changed after collection")
    stored = json.loads(raw.decode("utf-8"))
    owner = tuple(stored.get(field) for field in owners)
    if owner != tuple(entry.get(field) for field in owners):
        raise ValueError(f"{name} holds the features of {owner[0]} {owner[1]}")
    rest = {k: v for k, v in entry.items() if k != "file"}
    return {**rest, **{k: stored[k] for k in ("columns", "details", "features")}}


def _expanded(data: dict) -> dict:
    backends = [
        _features(b) if isinstance(b, dict) and "columns" in b else b
        for b in data["backends"]
    ]
    cells = [_features(c) if "columns" in c else c for c in data.get("pairs", [])]
    return {
        **data,
        "backends": backends,
        **({"pairs": cells} if "pairs" in data else {}),
    }


def loads(text: str) -> dict:
    """The report in ``text``, with each backend's features as dictionaries again."""
    return _expanded(json.loads(text))


def load(path: Path) -> dict:
    """The report in ``path``, reading the feature file each backend or matrix cell names, if any, from the same
    directory."""
    data = json.loads(path.read_text(encoding="utf-8"))
    backends = [
        _linked(b, path.parent) if isinstance(b, dict) and "file" in b else b
        for b in data["backends"]
    ]
    linked = {**data, "backends": backends}
    if "pairs" in data:
        linked["pairs"] = [
            (
                _linked(c, path.parent, CELL_FILE, ("source", "target"))
                if isinstance(c, dict) and "file" in c
                else c
            )
            for c in data["pairs"]
        ]
    return _expanded(linked)


def write(report: dict, path: Path) -> None:
    path.write_text(dumps(report), encoding="utf-8")


def summary(report: dict) -> str:
    """One line per language and direction, for terminals and CI logs, then the matrix translations that ran wrong."""
    lines = [
        f"{'backend':<16}{'score':>7}  " + "  ".join(f"{name:>9}" for name in OUTCOMES)
    ]
    for backend in report["backends"]:
        label = (
            "CrossGL IR"
            if backend["language"] == ir.LANGUAGE
            else f"{backend['language']} {backend['direction']}"
        )
        if not backend["offered"]:
            lines.append(f"{label:<16}{'-':>7}  not measured: {backend['reason']}")
            continue
        score = "n/a" if backend["score"] is None else f"{backend['score']:.1f}%"
        lines.append(
            f"{label:<16}{score:>7}  "
            + "  ".join(f"{backend['counts'][o]:>9}" for o in OUTCOMES)
        )
    for cell in report.get("pairs", []):
        label = f"{cell['source']} to {cell['target']}"
        score = "n/a" if cell["score"] is None else f"{cell['score']:.1f}%"
        lines.append(
            f"{label:<16}{score:>7}  "
            + "  ".join(f"{cell['counts'][o]:>9}" for o in OUTCOMES)
        )
    return "\n".join(lines + _failed_runs(report))


def _failed_runs(report: dict) -> list[str]:
    """The features of each translation matrix cell whose translation the reference tool accepts and a run finds wrong.

    A CI log is all that is left of a cell measured on a branch, and one line names what to reproduce.
    """
    lines = []
    for cell in report.get("pairs", []):
        failed: dict[str, list[str]] = {}
        for feature in cell["features"]:
            failure = execution.failure(feature.get("detail") or "")
            if failure:
                failed.setdefault(failure, []).append(feature["name"])
        for failure, names in sorted(failed.items()):
            lines.append(
                f"{cell['source']} to {cell['target']} {failure}: {', '.join(names)}"
            )
    return lines
