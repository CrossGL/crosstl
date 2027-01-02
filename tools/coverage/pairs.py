"""The translation matrix: how CrossTL translates each offered source language straight to each other target.

A cell ``A -> B`` holds the features of A's input row that B can express too: those whose semantic feature, the key
the CrossGL IR row groups output features by (:func:`.ir.groups`), is also the key of a feature of B's output row. A
feature of A without such a partner is outside the cell, as an :data:`.templates.ABSENT` construct is outside a row,
and so is one whose probe runs in a stage B lacks (:func:`outside`). The cells ``A -> A`` are the input rows
themselves, so the matrix measures only the other cells.

A cell's feature is measured as a user translates a file: CrossTL translates A's native probe to B in one call,
``crosstl.translate(probe, backend=B)``, which imports it to CrossGL and generates B. The translation is judged by
the rules of B's output row (:func:`.runner.run_output`): a typed diagnostic is a refusal; B's validator rejecting
it, a placeholder comment, a lost anchor or a crash is wrong. A uniform-shaped probe also needs A's compiler because
it differs from A's input probe. Normally A's input row records this check, so a feature that row leaves untested is
untested in A's cells too (:func:`plan`). Where both ends lower to SPIR-V, :mod:`.execution` runs the native probe and
the translation on the same runtime, and a translation that computes something else is wrong. Where only B does, as in
Metal to HLSL, the translation of a language construct runs beside B's own probe of it (:func:`stand_in`).

``python -m tools.coverage run --pairs REPORT --backend B`` measures the cells into B that a merged report of every
row defines, and ``merge`` adds them to the rows as the report's ``pairs``, made to agree with the rows measured
beside them (:func:`reconcile`). CI measures cells in its nightly and manual runs only, so ``publish`` carries the
last measured matrix into the reports of the runs between, with the commit it was measured at. GitHub starts the
nightly run hours late, so a push to ``main`` that finds the published matrix older than :data:`MAX_AGE` starts a
manual run (:func:`due`).
"""

from __future__ import annotations

import datetime
import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace

from . import (
    constructs,
    decorations,
    entries,
    execution,
    gles_extensions,
    gles_opencl_calls,
    gles_opencl_exchange,
    gles_opencl_ids,
    gles_opencl_shared,
    ir,
    model,
    placeholders,
    probes,
    runner,
    scalar_operators,
    spirv_fallback,
    spirv_input,
    storage_writes,
    validators,
    vulkan_projections,
)
from .model import MATRIX_AGE_HOURS, PAIR, Feature, Result, Score, Type
from .webgl_textures import NAMES as WEBGL_TEXTURES

DIRECTION = PAIR
MAX_REPLAY_BYTES = 8192
MAX_AGE = datetime.timedelta(hours=MATRIX_AGE_HOURS)
# Most matrix cells run with their target. Only the Metal host has both xcrun
# for the uniform-shaped source and glslang for its WebGL translation.
COMPILER_HOSTS = {("metal", "webgl"): "metal"}
# The stages a target cannot hold a program of, and why. Every WebGL probe is a fragment shader because GLSL ES 3.00
# has no compute stage (:class:`.languages.WebGL`), so another language's compute probe has no translation to it.
_MISSING_STAGES = {"webgl": {"compute": "GLSL ES 3.00 has no compute stage"}}
# The stage a source language's probe of a feature is a program of, when it differs from the feature's stage: a WebGL
# probe of a compute-stage feature is a fragment shader, so its translation is checked as one.
_PROBE_STAGES = {"webgl": {"compute": "fragment"}}
# How a dialect says that its language has no such type at all ("Metal has no double type", "WGSL has no int
# matrices"), as opposed to having no probe for it yet.
_ABSENT_TYPE = re.compile(r"\bhas no \S+ (type|matrices)\b")
# The targets without storage buffers, and why. A function's or a method's probe (:func:`.probes.build`) reads its
# arguments from storage buffers and writes its result to one in every source language, so its translation would be
# refused for the buffers whatever it does with the function. A cell into such a target translates the source's
# uniform-shaped probe instead (:mod:`.uniform_probes`), as the target's own probes are (:class:`.languages.WebGL`).
_NO_STORAGE_BUFFERS = {
    "webgl": (
        "GLSL ES 3.00 has no storage buffers: its storage qualifiers have no buffer (section 4.3)"
    )
}
# The modes a source's programs of a stage leave to the pipeline and a target states only in that stage's shader, by
# source and stage, with those targets and why. A translation has nothing to take the modes from, whatever the probe.
_PIPELINE_MODES = {
    ("metal", "tessellation-evaluation"): (
        frozenset({"glsl", "gles"}),
        "Metal sets a patch's partitioning and winding on the render pipeline (MTLRenderPipelineDescriptor's "
        "tessellationPartitionMode and tessellationOutputWindingOrder, pow2 and clockwise by default), while GLSL "
        "states the spacing and the vertex order only in the evaluation shader's input layout, as equal, "
        "fractional even or fractional odd spacing, with no pow2 spacing (GLSL 4.60 and GLSL ES 3.20, section "
        "4.4.1.1)",
    ),
}


# The constructs whose probe in a source language measures a layout of that language's own, so that another language's
# probe computes something else: OpenCL C sizes a ``float3`` as 16 bytes, and its probes put a float after one at offset
# 16 where every other language's has it at 12.
_OWN_LAYOUT = {"opencl": frozenset({"struct-buffer-packing", "uniform-vector-packing"})}


@dataclass(frozen=True, order=True)
class Member:
    """A feature of a cell's source language, its semantic key and the target's features with that key, each as
    ``(category, name)``."""

    category: str
    name: str
    key: str
    partners: tuple[tuple[str, str], ...]


def _offered(backends: list[dict], direction: str) -> list[dict]:
    return [
        b
        for b in backends
        if b["direction"] == direction and b.get("offered") and b.get("features")
    ]


def is_row(source: str, target: str) -> bool:
    """Whether the cell ``source -> target`` is ``source``'s input row rather than a cell of its own."""
    return target == source


def keys(backends: list[dict]) -> dict[tuple[str, str, str], str]:
    """The semantic key of each feature of the offered rows, by ``(language, category, name)``.

    An output row's features take the keys :func:`.ir.groups` gives them, and the language's input row lists the
    same features. A language with only an input row in an older report has no semantic ids: its constructs take the
    construct's own id (:func:`.constructs.semantic_id`), and a function takes the key of the output functions that
    CrossGL spells the same way when they are one semantic feature. Its other features are keys of their own.
    """
    keyed: dict[tuple[str, str, str], str] = {}
    alike: dict[str, set[str]] = {}
    for key, members in ir.groups(backends).items():
        for language, feature in members:
            keyed[language, feature["category"], feature["name"]] = key
            if feature["category"] == "function":
                alike.setdefault(ir.spelling(feature), set()).add(key)
    outputs = {language for language, _, _ in keyed}
    for backend in _offered(backends, "input"):
        language = backend["language"]
        if language in outputs:
            continue
        for feature in backend["features"]:
            category, name = feature["category"], feature["name"]
            spelled = ir.spelling(feature)
            shared = alike.get(spelled, set()) if category == "function" else set()
            probe = Feature(language, category, name, None)
            if constructs.is_construct(probe):
                key = constructs.semantic_id(probe)
            elif len(shared) == 1:
                (key,) = shared
            else:
                key = f"{language}/{spelled}"
            keyed[language, category, name] = key
    return keyed


def cells(backends: list[dict]) -> dict[tuple[str, str], list[Member]]:
    """The features of every cell of the matrix, by ``(source, target)``, for each offered input row and each
    offered output row that is not the input row itself; a cell whose languages share no feature is empty.
    """
    keyed = keys(backends)
    targets: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for backend in _offered(backends, "output"):
        by_key = targets.setdefault(backend["language"], {})
        for feature in backend["features"]:
            entry = (feature["category"], feature["name"])
            by_key.setdefault(keyed[(backend["language"], *entry)], []).append(entry)
    matrix: dict[tuple[str, str], list[Member]] = {}
    for backend in sorted(_offered(backends, "input"), key=lambda b: b["language"]):
        source = backend["language"]
        for target, by_key in sorted(targets.items()):
            if is_row(source, target):
                continue
            members = []
            for feature in backend["features"]:
                key = keyed.get((source, feature["category"], feature["name"]), "")
                if key in by_key:
                    partners = tuple(sorted(by_key[key]))
                    members.append(
                        Member(feature["category"], feature["name"], key, partners)
                    )
            matrix[source, target] = sorted(members)
    return matrix


def choose_partner(candidates: list[Feature], feature: Feature) -> Feature:
    """The feature of the target whose checks a cell's translation of ``feature`` gets.

    The target's feature of the same name comes first, as HLSL's InterlockedCompareExchangeFloatBitwise translates
    to Slang's: the translation is validated for the compiler target the target's row probes that feature for, which
    is Slang's fallback target when SPIR-V cannot express it, though another feature of the same meaning compiles
    for SPIR-V. Otherwise the partner is one probed for the target language's usual compiler target when there is
    one, so the translation is validated as a user's would be.
    """
    return min(
        candidates,
        key=lambda f: (
            (f.category, f.name) != (feature.category, feature.name),
            f.target != "",
            f.category,
            f.name,
        ),
    )


def outside(feature: Feature, target: str) -> str:
    """Why ``target`` cannot hold the program of ``feature``'s native probe at all; empty when it can.

    The probe runs in a stage the target lacks, or its signature has a value type the target has none of, as Metal
    has no double: the target's dialect says so when asked to spell the type (:data:`_ABSENT_TYPE`). A type the
    dialect cannot spell only for want of a probe is no reason, since the target's own feature has its own probe.
    """
    missing = _MISSING_STAGES.get(target, {}).get(feature.stage, "")
    dialect = probes.DIALECTS.get(target)
    if missing or feature.signature is None or dialect is None:
        return missing
    signature = feature.signature
    for kind in (signature.result, *(param.type for param in signature.params)):
        if kind.opaque:
            continue
        try:
            dialect.type(Type(kind.scalar, kind.shape))
        except probes.ProbeError as error:
            if _ABSENT_TYPE.search(str(error)):
                return str(error)
    return ""


def unmeasurable(feature: Feature, source: str, target: str) -> str:
    """Why translating ``source``'s native probe of ``feature`` to ``target`` would show nothing about the feature,
    which the cell then leaves untested; empty when the translation shows something.

    The source leaves to the pipeline what the target must state in the shader (:data:`_PIPELINE_MODES`), so a
    translation has nothing to take it from. Unlike a stage the target lacks (:func:`outside`), the target has the
    feature, so the cell keeps it, untested.
    """
    targets, reason = _PIPELINE_MODES.get((source, feature.stage), ((), ""))
    return reason if target in targets else ""


def uniform_shaped(feature: Feature, source: str, target: str) -> bool:
    """Whether the cell translates ``source``'s uniform-shaped probe of ``feature`` (:mod:`.uniform_probes`) rather
    than its native one: ``target`` has no storage buffers (:data:`_NO_STORAGE_BUFFERS`), and the feature is a
    function or a method, whose probe reads and writes them."""
    return (
        target in _NO_STORAGE_BUFFERS
        and source != target
        and not constructs.is_construct(feature)
    )


def _shaped_rejection(feature: Feature, source: str, probe: probes.Probe) -> str:
    """Why ``source``'s uniform-shaped probe of ``feature`` cannot stand in for its native one, which its input row
    checks: its reference compiler is missing or rejects it. Empty when the compiler accepts it.
    """
    if not validators.available(source, feature.target):
        tool = validators.missing(source, feature.target) or validators.TOOLS[source]
        return f"{tool} is not installed to check the uniform-shaped {source} probe"
    _, verdict = runner._native_verdict(feature, source, probe.source, probe.entry)
    if verdict.accepted:
        return ""
    return f"the uniform-shaped {source} probe is rejected: {verdict.log}"


def _untested_in_row(source: str, reason: str) -> str:
    """Why a cell leaves untested a feature that its source's input row leaves untested for ``reason``."""
    return f"untested in the {source} input row" + (f": {reason}" if reason else "")


@dataclass
class Plan:
    """What measuring the cells into some targets takes: the runner jobs, the results that need no job, and every cell
    measured, an empty one included."""

    jobs: list[tuple] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    cells: list[tuple[str, str]] = field(default_factory=list)


def plan(
    backends: list[dict],
    targets: Iterable[str],
    catalog: Callable[[str], list[Feature]],
    names: Iterable[str] = (),
    *,
    hosts: Mapping[tuple[str, str], str] | None = None,
    versions: Mapping[str, str | None] | None = None,
    staged: Mapping[str, tuple[dict, dict]] | None = None,
) -> Plan:
    """How to measure every cell of the rows ``backends`` whose target is one of ``targets``.

    ``catalog`` gives a language's features (:func:`.features.load`), and ``names``, when given, keeps only the
    features with those names. The rows define the cells (:func:`cells`); a feature the catalog no longer lists, as
    one a report from another commit names, is left out, and so is a feature whose probe runs in a stage the target
    lacks (:func:`outside`). A feature its source's input row leaves untested is untested in each of its cells too:
    the source's compiler rejects the probe, or the row could not check it, so translating the probe would show
    nothing about CrossTL. So is one whose translation to the target would show nothing for another reason
    (:func:`unmeasurable`). When splitting a run by compiler, ``hosts`` moves entire cells
    to the named job so a merge still has exactly one measurement per cell. The input rows' validator
    ``versions`` identify the DXC and slangc assemblies a Metal worker can revalidate. Prefer
    the same run's ``staged`` modules when the published row was built with another recipe.
    """
    wanted, only = set(targets), set(names)
    hosts = hosts or {}
    listed: dict[str, dict[tuple[str, str], Feature]] = {}

    def lookup(language: str, entry: tuple[str, str]) -> Feature | None:
        if language not in listed:
            listed[language] = {(f.category, f.name): f for f in catalog(language)}
        return listed[language].get(entry)

    rows = {
        b["language"]: {(f["category"], f["name"]): f for f in b["features"]}
        for b in _offered(backends, "input")
    }
    measured = Plan()
    for (source, target), members in cells(backends).items():
        if hosts.get((source, target), target) not in wanted:
            continue
        measured.cells.append((source, target))
        for member in members:
            entry = (member.category, member.name)
            feature = lookup(source, entry)
            if feature is None or (only and member.name not in only):
                continue
            if outside(feature, target):
                continue
            row = rows[source][entry]
            if row["outcome"] == "untested":
                detail = _untested_in_row(source, row.get("detail", ""))
                measured.results.append(
                    Result(feature, DIRECTION, "untested", detail, into=target)
                )
                continue
            reason = unmeasurable(feature, source, target)
            if reason:
                measured.results.append(
                    Result(feature, DIRECTION, "untested", reason, into=target)
                )
                continue
            candidates = [
                partner
                for partner in (lookup(target, named) for named in member.partners)
                if partner is not None
            ]
            if candidates:
                job = (feature, DIRECTION, target, choose_partner(candidates, feature))
                if (source, target) == ("spirv", "metal") and row[
                    "outcome"
                ] == "supported":
                    if staged and feature.key in staged:
                        job += (staged[feature.key],)
                    elif isinstance(row.get("native_spirv"), dict) and isinstance(
                        versions, Mapping
                    ):
                        job += ((row["native_spirv"], versions),)
                measured.jobs.append(job)
    return measured


def scored(features: list[dict]) -> dict:
    """Recount a measured cell after omitting features without usable evidence."""
    score = Score()
    for feature in features:
        score.add(feature["outcome"])
    return {
        "score": None if score.percent is None else round(score.percent, 1),
        "counts": score.counts,
    }


def _recount(cell: dict, features: list[dict]) -> dict:
    """Keep only executions for probes that survived reconciliation.

    Older matrices counted executions without recording which probes ran. Their totals are still useful until
    the cell changes. Once a probe leaves the cell we can no longer tell how many of the others actually ran.
    """
    if not cell.get("executed") or features == cell["features"]:
        return cell
    kept = {
        k: v for k, v in cell.items() if k not in ("runtime", "executions", "executed")
    }
    if sum(bool(f.get("runtime")) for f in cell["features"]) != cell["executed"]:
        return kept
    # A pair has at most one runtime. Both sides run on the same device.
    runs = Counter(f["runtime"] for f in features if f.get("runtime"))
    if runs:
        kept.update(
            runtime=", ".join(sorted(runs)), executions=dict(sorted(runs.items()))
        )
    return {**kept, "executed": sum(runs.values())}


def reconcile(report: dict, previous: dict | None = None) -> dict:
    """``report`` with a translation matrix that agrees with its rows, stamped with where the matrix was measured.

    The cells are the report's own when its runners measured them, as the nightly run's do, and otherwise those of
    ``previous``, the report published before it, so that a run that measures only rows still publishes the latest
    matrix. ``matrix`` names the commit and date the cells were measured at. Either way, each cell keeps only the
    features that the report's rows put in it (:func:`cells`), a feature that the source's input row now leaves
    untested is untested in the cell too, and every cell is scored again; a cell the rows no longer define is dropped.
    A report without cells and without ``previous`` cells is returned as it is.
    """
    if "pairs" in report:
        measured = report["pairs"]
        stamp = {"commit": report.get("commit", ""), "date": report.get("date", "")}
    elif previous and previous.get("pairs"):
        measured = previous["pairs"]
        stamp = previous.get("matrix") or {
            "commit": previous.get("commit", ""),
            "date": previous.get("date", ""),
        }
    else:
        return report
    current = cells(report["backends"])
    untested = {
        (b["language"], f["category"], f["name"]): f.get("detail", "")
        for b in _offered(report["backends"], "input")
        for f in b["features"]
        if f["outcome"] == "untested"
    }
    kept = []
    for cell in measured:
        source, target = cell["source"], cell["target"]
        if (source, target) not in current:
            continue
        members = {(m.category, m.name) for m in current[source, target]}
        features = []
        for feature in cell["features"]:
            entry = (feature["category"], feature["name"])
            if entry not in members:
                continue
            reason = untested.get((source, *entry))
            if reason is not None and feature["outcome"] != "untested":
                feature = {
                    **{
                        k: v
                        for k, v in feature.items()
                        if k not in ("runtime", "unrun", "runtime_failures")
                    },
                    "outcome": "untested",
                    "detail": _untested_in_row(source, reason),
                }
            features.append(feature)
        kept.append(
            {**_recount(cell, features), **scored(features), "features": features}
        )
    return {**report, "pairs": kept, "matrix": stamp}


def due(
    published: dict | None,
    now: datetime.datetime,
    max_age: datetime.timedelta = MAX_AGE,
) -> bool:
    """Whether a run should measure the matrix again: ``published``, the report the coverage branch carries, has no
    cells, or has cells measured more than ``max_age`` before ``now``.

    The age is that of the stamp :func:`reconcile` writes, falling back to the report's own date; a stamp without a
    readable date counts as old, so that a matrix is never kept for want of one.
    """
    if not published or not published.get("pairs"):
        return True
    stamp = published.get("matrix") or {"date": published.get("date", "")}
    try:
        measured = datetime.datetime.fromisoformat(str(stamp.get("date", "")))
    except ValueError:
        return True
    if measured.tzinfo is None:
        measured = measured.replace(tzinfo=datetime.UTC)
    return now - measured > max_age


def _partner_verdict(
    feature: Feature, source: str, target: str, partner: Feature
) -> tuple[Feature, validators.Verdict | None]:
    """``partner`` and its native verdict, if available. As in the target's output row, a rejected probe
    for the usual compiler target is retried for the fallback one (:func:`.runner._native_verdict`).
    """
    if target not in probes.DIALECTS or not validators.available(
        target, partner.target
    ):
        return partner, None
    try:
        native = probes.build(partner, target)
    except probes.ProbeError:
        return partner, None
    runner._keep(
        feature, f"to-{target}", source, "partner" + native.suffix, native.source
    )
    partner, verdict = runner._native_verdict(
        partner, target, native.source, native.entry
    )
    return partner, verdict


def _fallback_target(feature: Feature, target: str, partner: Feature) -> str:
    """``target``'s fallback compiler target (:data:`.runner.FALLBACK_TARGETS`) when the target's own probe of
    ``partner`` with the types of ``feature``'s probe compiles only for it; empty otherwise.

    The partner's probe can use other types than the source's: Slang's InterlockedCompareStoreFloatBitwise is
    generic, its probe stores ints and compiles for SPIR-V, while an HLSL probe stores floats, which slangc compiles
    only for HLSL. A translation the usual compiler target rejects is then validated for the fallback one, as the
    target's row validates its own probe of that program (:func:`.runner._native_verdict`).
    """
    fallback = runner.FALLBACK_TARGETS.get(target, "")
    if (
        not fallback
        or partner.target
        or feature.signature is None
        or target not in probes.DIALECTS
        or not validators.available(target, fallback)
    ):
        return ""
    same = replace(partner, signature=feature.signature)
    try:
        native = probes.build(same, target)
    except probes.ProbeError:
        return ""
    probed, verdict = runner._native_verdict(same, target, native.source, native.entry)
    return fallback if verdict.accepted and probed.target == fallback else ""


def _width_probe(target: str, width: int) -> str:
    """Compute a source-specific numeric subgroup width on the target runtime.

    PTX WARP_SZ is 32 on every CUDA compute capability (CUDA C++ Programming
    Guide, Technical Specifications per Compute Capability). A Vulkan device
    can report another subgroup size, even for a one-thread workgroup.

    OpenCL C get_sub_group_size() counts the work-items in the current
    subgroup (OpenCL C, Sub-Group Functions). With one work-item in the
    entire workgroup this is necessarily one on every OpenCL device.
    """
    dialect = probes.DIALECTS["glsl" if target == "spirv" else target]
    scalar = dialect.type(Type("float"))
    source = dialect.kernel(
        [(scalar, "fin"), (scalar, "outp")], [f"outp[i] = fin[i] + {width}.0;"]
    )
    return execution.as_spirv("glsl", source) if target == "spirv" else source


def stand_in(feature: Feature, source: str, target: str, partner: Feature) -> str:
    """``target``'s own probe of the construct ``feature``, which stands in for ``source``'s native one where no runtime
    runs that (:func:`.execution.stands_in`); empty when there is none.

    Skip constructs with a source-specific storage layout. For CUDA and OpenCL C the numeric width probe uses
    the source's width, while grouping, lane and collective operations keep their usual probes.
    """
    if (
        not execution.stands_in(source, target)
        or not constructs.is_construct(feature)
        or partner.name != feature.name
        or feature.name in _OWN_LAYOUT.get(source, ())
    ):
        return ""
    try:
        if execution.reads_subgroup_size(feature):
            if source == "cuda":
                return _width_probe(target, 32)
            if source == "opencl":
                # Never assume the device's grouping for larger or unspecified shapes.
                if (
                    "reqd_work_group_size(1, 1, 1)" not in probes.build(
                        feature, source
                    ).source
                ):
                    return ""
                return _width_probe(target, 1)
        if target == "spirv":
            return spirv_input.build(partner).source
        if feature.name in scalar_operators.NAMED_VECTOR_GROUPS:
            # Match the source's original single store, even in dialects
            # that add component checks on their own input and output rows.
            return probes.build(feature, target).source
        return probes.build(partner, target).source
    except probes.ProbeError:
        return ""


def _same_body(original, observed, name, *, function=False):
    """Permit only the row template's color writes and its unwritten-value sentinel."""
    if name == "short-circuit-logic":
        observed, initialized = re.subn(
            r"(?m)^    outp\[0\] = (?:-99\.0|\(-99\.0\));\n(?=    if )",
            "",
            observed,
            count=1,
        )
        if not initialized:
            return False
    if function and name in WEBGL_TEXTURES:
        color = (
            r"vec4\(vec2\(outp\[0\]\), 2\.0, 3\.0\)"
            if name == "textureSize"
            else r"outp\[0\]"
        )
    else:
        first = r"(?:float\(\(?(?:uint\()?)?outp\[0\]" if function else r"outp\[0\], "
        color = r"vec4\(" + first + r"[^;\n]+\)"
    body, count = re.subn(r"(?m)^ +color = " + color + r";\n", "", observed)
    return body == original and count == (2 if name == "early-return" else 1)


def _webgl_projection(row, visible, label):
    feature, target = row.feature, row.into
    source, folder = feature.language, f"to-{target}"
    runner._keep(feature, folder, source, f"{label}.frag", visible.source)
    verdict = runner._validated(source, visible.source, "fragment", visible.entry)
    if not verdict.accepted:
        return replace(
            row, unrun=f"native {label} fragment failed validation\n{verdict.log}"
        )
    try:
        other = runner.translate(
            visible.source,
            visible.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[source],
            **runner.probe_options(feature),
        )
    except (runner.Broken, runner.Refused) as error:
        return replace(row, unrun=f"projected fragment did not translate\n{error}")
    runner._keep(feature, folder, source, f"translated-{label}.frag", other)
    verdict = runner._validated(target, other, "fragment")
    if not verdict.accepted:
        return replace(
            row, unrun=f"translated projection failed validation\n{verdict.log}"
        )
    return replace(row, sources=(visible.source, other))


def _es_function_pair(row, probe, translated):
    from . import webgl_es_functions as functions

    feature = row.feature
    visible = replace(probe, source=functions.projected(feature.name, probe.source))
    colors = _webgl_projection(row, visible, "projected")
    if colors.unrun:
        return colors
    other = functions.companion(feature, visible.source)
    if other:
        kind = execution.webgl_pairs.companion_kind(feature)
        companion = _webgl_projection(
            row, replace(visible, source=other), f"projected-{kind}"
        )
        if companion.unrun:
            return companion
        row = replace(row, companion_sources=companion.sources)
    result = replace(
        row, sources=(probe.source, translated), projected_colors=colors.sources
    )
    if not functions.verified(result):
        return replace(
            row,
            companion_sources=(),
            unrun="unexpected ES function or projected WebGL body",
        )
    return result


def _webgl_pair(row, probe, translated):
    """Preserve the original body and separately validate any companion."""
    feature = row.feature
    source = feature.language
    stage = "vertex" if feature.stage == "vertex" else "fragment"
    verdict = runner._validated(source, probe.source, stage, probe.entry)
    if not verdict.accepted:
        return replace(
            row, unrun=f"native original {stage} failed validation\n{verdict.log}"
        )
    if feature.name in execution.webgl_pairs.ORIGINALS:
        return replace(row, sources=(probe.source, translated))
    if source == "gles":
        return _es_function_pair(row, probe, translated)
    color = execution.webgl.projection(feature, pair=True)
    visible = runner._webgl_struct_probe(
        feature, source, fragment_color=color
    ) or probes.build(
        feature,
        source,
        fragment_color=color,
        keep_webgl_arguments=True,
    )
    original = _webgl_projection(row, visible, "projected")
    if original.unrun:
        return original
    function = feature.category == "function"
    if not (
        _same_body(probe.source, visible.source, feature.name, function=function)
        and _same_body(translated, original.sources[1], feature.name, function=function)
    ):
        return replace(row, unrun="projected fragment changes the original probe body")
    kind = execution.webgl_pairs.companion_kind(feature)
    if not kind:
        return original
    other = probes.build(feature, source, fragment_color=color)
    if not execution.webgl_pairs.valid_companion(feature, visible.source, other.source):
        return replace(row, unrun=f"unexpected WebGL {kind} companion")
    companion = _webgl_projection(row, other, f"projected-{kind}")
    if companion.unrun:
        return companion
    return replace(original, companion_sources=companion.sources)


def _storage_offset(language: str, source: str) -> int:
    """The kernel importers reserve one binding per program-scope constant before the parameters.

    The probe templates declare one global per line. Count those declarations in the original
    kernel, independently of the emitted shader. A literal OpenCL sampler has no buffer slot.
    """
    if language in ("cuda", "hip"):
        globals_text = source.partition("__global__")[0]
        return sum(
            line.startswith("__constant__ ") for line in globals_text.splitlines()
        )
    if language == "opencl":
        globals_text = source.partition("__kernel")[0]
        return sum(
            line.startswith("__constant ")
            and not line.startswith("__constant sampler_t ")
            for line in globals_text.splitlines()
        )
    return 0


def _workgroup_programs(feature, target, probe):
    language = feature.language
    native = (
        gles_opencl_exchange.companion(feature.name, probes.DIALECTS[language])
        if feature.name in gles_opencl_shared.GROUPS
        else gles_opencl_ids.larger_group(
            probe, language, swizzle=feature.name == "swizzle"
        )
    )
    if not native:
        return (), "missing native workgroup or address"
    if not validators.available(language) or not validators.available(target):
        return (), "missing workgroup compiler"
    reference = runner._validated(language, native, "compute", probe.entry)
    if not reference.accepted:
        return (), f"native compiler: {reference.log}"
    try:
        shader = runner.translate(
            native,
            probe.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[language],
            **runner.probe_options(feature),
        )
    except (runner.Refused, runner.Broken) as error:
        return (), str(error)
    translated = runner._validated(target, shader, "compute")
    if not translated.accepted:
        return (), f"target compiler: {translated.log}"
    return (native, shader), ""


def _direct_compute(row, probe):
    """Keep the original template and any second translation on the generation side.

    Execution checks the exact template against the sources it receives and
    reruns both launches. It does not rebuild probes or invoke the translator.
    """
    feature = row.feature
    companion, error, templates = (), "", ()
    if feature.name in gles_opencl_shared.GROUPS:
        # Use the target layout to bound accesses, never to supply a result.
        templates = (
            probes.build(replace(feature, language=row.into), row.into).source,
            gles_opencl_exchange.companion(feature.name, probes.DIALECTS[row.into]),
        )
    if templates or feature.name in gles_opencl_ids.NAMES:
        companion, error = _workgroup_programs(feature, row.into, probe)
    elif feature.name in gles_opencl_calls.GROUPS:
        target = probes.build(replace(feature, language=row.into), row.into)
        templates = (target.source, "")
    return replace(
        row,
        direct=model.DirectCompute(
            feature,
            probe.source,
            companion,
            error,
            templates,
            glsl_source=probe.glsl_source,
        ),
        storage_offset=_storage_offset(feature.language, probe.source),
    )


def _counter_fence_pair(row, probe, translated, verdict):
    """Validate both original fences and translate a two-lane counter exchange separately."""
    from . import gles_fences

    f, target = row.feature, row.into
    source = f.language
    row = replace(row, sources=(probe.source, translated))
    original = runner._validated(
        source, probe.source, "compute", probe.entry, validators.GLSL_TREE
    )
    if not original.accepted:
        return replace(row, unrun=f"the native fence failed validation\n{original.log}")
    gap = runner._check_glsl_fence(
        row, original.log, native=True
    ) or runner._check_glsl_fence(row, verdict.log, native=False)
    if gap:
        return gap
    exchange = gles_fences.source(f.name, probes.DIALECTS[source])
    folder = f"to-{target}"
    runner._keep(f, folder, source, "exchange.comp", exchange)
    checked = runner._validated(source, exchange, "compute", probe.entry)
    if not checked.accepted:
        return replace(
            row, unrun=f"the native fence exchange failed validation\n{checked.log}"
        )
    try:
        other = runner.translate(
            exchange,
            probe.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[source],
            **runner.probe_options(f),
        )
    except (runner.Broken, runner.Refused) as error:
        return replace(row, unrun=f"the fence exchange did not translate\n{error}")
    runner._keep(f, folder, source, "translated-exchange.comp", other)
    checked = runner._validated(target, other, "compute")
    if not checked.accepted:
        return replace(
            row, unrun=f"the translated fence exchange failed validation\n{checked.log}"
        )
    return replace(row, companion_sources=(exchange, other))


def _sampler_pair(row: Result, probe: probes.Probe, translated: str) -> Result:
    """Keep the validated storage probe. A second translation tests nonzero offsets and implicit LOD."""
    from . import gles_fragment_textures

    f, target = row.feature, row.into
    row = replace(row, sources=(probe.source, translated))
    source = f.language
    if not validators.available(source):
        return replace(row, unrun=f"missing {source} fragment validator")
    dialect = probes.DIALECTS[source]
    companion = gles_fragment_textures.source(f.name, dialect)
    folder = f"to-{target}"
    runner._keep(f, folder, source, "gradient.frag", companion)
    for label, text in (("original", probe.source), ("gradient", companion)):
        verdict = runner._validated(source, text, "fragment", probe.entry)
        if not verdict.accepted:
            return replace(
                row,
                unrun=f"the native {label} fragment failed validation\n{verdict.log}",
            )
    try:
        other = runner.translate(
            companion,
            probe.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[source],
            **runner.probe_options(f),
        )
    except (runner.Broken, runner.Refused) as error:
        return replace(row, unrun=f"the gradient probe did not translate\n{error}")
    runner._keep(f, folder, source, "translated-gradient.frag", other)
    verdict = runner._validated(target, other, "fragment")
    if not verdict.accepted:
        return replace(
            row, unrun=f"the translated gradient failed validation\n{verdict.log}"
        )
    return replace(row, sampler_colors=(companion, other))


def run_pair(
    feature: Feature,
    source: str,
    target: str,
    partner: Feature,
    retained: tuple[dict, Mapping[str, str | None]] | None = None,
) -> Result:
    """Translate ``feature``'s native probe in ``source`` straight to ``target`` and classify the translation.

    ``partner`` is the feature of ``target``'s row with the same semantic key (:func:`choose_partner`): the translation
    is validated for its compiler target and must keep its anchors. When ``target``'s compiler rejects its own probe of
    ``partner``, the target lacks the feature and the translation is untested, as the partner is in the target's output
    row. A supported translation that :func:`.execution.runs_pair` can run with its native probe, or with the one that
    stands in for it (:func:`stand_in`), carries both in ``sources``, for :mod:`.execution` to compare. Into a target
    without storage buffers the probe is uniform-shaped (:func:`uniform_shaped`), and the source's compiler must accept
    it, as the source's input row checks the native one.
    """

    driver, translated = None, ""
    tint_checked = False

    def result(outcome: str, detail: str = "") -> Result:
        tool = validators.TOOLS[target] if outcome in ("supported", "wrong") else ""
        verdict = Result(
            feature,
            DIRECTION,
            outcome,
            detail,
            tool,
            into=target,
            partner_target=partner.target,
            tint_checked=tint_checked,
        )
        return driver.judge(verdict, translated, partner=partner) if driver else verdict

    uniforms = uniform_shaped(feature, source, target)
    try:
        if source == "spirv":
            published = (
                spirv_fallback.recover(feature, *retained)
                if target == "metal" and retained
                else None
            )
            probe = published or spirv_input.build(feature, uniforms=uniforms)
        elif execution.webgl_pairs.supports(source, target) and (
            selection := runner._webgl_struct_probe(feature, source)
        ):
            # Translate the same legal WebGL expression with and without its color write.
            probe = selection
        else:
            probe = probes.build(feature, source, uniforms=uniforms)
    except probes.ProbeError as error:
        if uniforms:
            return result(
                "untested",
                f"the {source} probe reads and writes storage buffers, and "
                f"{_NO_STORAGE_BUFFERS[target]}; {error}",
            )
        return result("untested", str(error))
    folder = f"to-{target}"
    runner._keep(feature, folder, source, "probe" + probe.suffix, probe.source)
    if uniforms:
        rejected = _shaped_rejection(feature, source, probe)
        if rejected:
            return result("untested", rejected)
    partner, reference = _partner_verdict(feature, source, target, partner)
    stage = _PROBE_STAGES.get(source, {}).get(feature.stage, feature.stage)
    if reference and not reference.accepted:
        if reference.timed_out:
            return runner.validation_timeout(
                feature, DIRECTION, target, reference, native=True, partner=partner
            )
        if stage == partner.stage:
            driver = gles_extensions.retry(partner, target, reference.log)
        if not driver:
            return result(
                "untested", f"the target's own probe is rejected: {reference.log}"
            )
    options = runner.probe_options(feature)
    try:
        translated = runner.translate(
            probe.source,
            probe.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[source],
            **options,
        )
    except runner.Refused as error:
        return result("refused", str(error))
    except runner.Broken as error:
        return result("wrong", str(error))
    runner._keep(
        feature,
        folder,
        source,
        "translated" + validators.suffix(target, stage),
        translated,
    )
    if not validators.available(target, partner.target):
        tool = validators.missing(target, partner.target) or validators.TOOLS[target]
        return result("untested", f"{tool} is not installed")
    counter_fence = (
        {source, target} == {"glsl", "gles"}
        and feature.language == source
        and not driver
        and execution.opengl_pairs.counter_fence(feature)
        and partner == replace(feature, language=target)
    )
    profile = validators.GLSL_TREE if counter_fence else partner.target
    verdict = runner._validated(target, translated, stage, "", profile)
    if not verdict.accepted:
        fallback = _fallback_target(feature, target, partner)
        if fallback:
            partner = replace(partner, target=fallback)
            verdict = runner._validated(target, translated, stage, "", fallback)
    if verdict.timed_out:
        return runner.validation_timeout(
            feature, DIRECTION, target, verdict, partner=partner
        )
    if not verdict.accepted and not (driver and driver.unsupported(verdict.log)):
        failed = result("wrong", verdict.log)
        if len(probe.source.encode()) > MAX_REPLAY_BYTES:
            return failed
        return replace(
            failed,
            rejected={
                "source": probe.source,
                "suffix": probe.suffix,
                "sha256": hashlib.sha256(translated.encode()).hexdigest(),
            },
        )
    tint_checked = target == "wgsl" and validators.tint_passed(reference, verdict)
    comment = placeholders.placeholder(translated)
    if comment:
        return result("wrong", placeholders.detail(comment))
    lost = entries.missing(
        target, stage, translated, probe=probe.source
    ) or decorations.lost(partner, target, translated, imported=source)
    if lost:
        return result("wrong", lost)
    if (
        feature.language == source
        and partner.language == target
        and not driver
        and (
            execution.webgl_pairs.matches(feature, partner)
            or execution.webgl_from_gles.matches(feature, partner)
            or execution.webgl_from_vulkan.matches(feature, partner)
        )
    ):
        return _webgl_pair(result("supported"), probe, translated)
    if target == "spirv":
        ignored = spirv_input.ignores_nan(partner, translated)
        if ignored:
            return result("wrong", ignored)
    if (
        stage == "fragment"
        and feature.language == source
        and {source, target} == {"gles", "glsl"}
    ):
        from . import opengl_sampler_pairs

        if (
            partner.language == target
            and feature.name == partner.name
            and opengl_sampler_pairs.supports(feature)
            and opengl_sampler_pairs.supports(partner)
        ):
            return _sampler_pair(result("supported"), probe, translated)
    if counter_fence:
        return _counter_fence_pair(result("supported"), probe, translated, verdict)
    if stage != "compute":
        checked = result("supported")
        if (
            feature.language == source
            and partner.language == target
            and stage == feature.stage
            and execution.gles_vulkan_pairs.accepts(checked, partner)
        ):
            return runner._graphics_sources(checked, probe.source, translated)
        if (
            feature.language == source
            and partner.language == target
            and vulkan_projections.partners(feature, partner)
        ):
            return runner._varying_draw(checked)
        if (
            execution.vulkan_draws.accepts(checked)
            and execution.vulkan_draws.supports(partner, paired=True, translated=True)
            and feature.language == source
            and partner.language == target
            and partner.name == feature.name
            and stage == feature.stage
        ):
            return runner._graphics_sources(checked, probe.source, translated)
        return checked
    if (
        feature.language == source
        and partner.language == target
        and not driver
        and (direct := execution.DIRECT_PAIRS.get((source, target)))
        and direct.matches(feature, partner)
    ):
        return _direct_compute(
            replace(result("supported"), sources=(probe.source, translated)), probe
        )
    if execution.runs_pair(source, target):
        return replace(result("supported"), sources=(probe.source, translated))
    native = stand_in(feature, source, target, partner)
    if native:
        return replace(
            result("supported"),
            sources=(native, translated),
            reference=target,
            storage_offset=_storage_offset(source, probe.source),
            storage_format=options.get("storage_image_formats", {}).get("img")
            or storage_writes.surface_format(feature),
        )
    return result("supported")
