"""Compare unchanged desktop GLSL 4.60 scalar probes on lavapipe with their PoCL translations."""

from __future__ import annotations

import re
from dataclasses import replace

from . import gles_from_opencl as shared
from . import lowering, opencl_compute, opencl_from_gles, validators
from .model import PAIR

DEVICES = ("vulkan-lavapipe", opencl_compute.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = "The GLSL reference and translated PoCL device were not both selected"

_HEADER = (
    "#version 460\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
)
_TYPES = {"iin": "int", "fin": "float", "outp": "float"}


def matches(feature, partner):
    return (
        feature.language == "glsl"
        and shared._construct(feature)
        and partner == replace(feature, language="opencl")
    )


def _layout(source):
    """Only known storage blocks at set zero, with a private word per invocation."""
    names = opencl_from_gles._inputs(source)
    if names not in (["fin"], ["iin"], ["fin", "iin"]):
        return False
    prefix = _HEADER + "".join(
        f"layout(std430, binding = {slot}) buffer B{slot} {{ {_TYPES[name]} {name}[]; }};\n"
        for slot, name in enumerate([*names, "outp"])
    )
    if not source.startswith(prefix):
        return False
    prelude, entry, body = source[len(prefix) :].partition(
        "void main() {\n    uint i = gl_GlobalInvocationID.x;\n"
    )
    return (
        bool(entry)
        and not re.search(r"\b(?:fin|iin|outp)\b", prelude)
        and not re.search(
            r"\b(?:buffer|uniform|layout|shared|uin)\b|#|/\*|//|\\", prelude + body
        )
        and shared._per_invocation(body)
    )


def accepts(row):
    return (
        row.direction == PAIR
        and row.feature.language == "glsl"
        and row.into == "opencl"
        and not (row.reference or row.partner_target or row.storage_offset)
        and len(row.sources) == 2
        and shared._construct(row.feature)
        and shared.original(row)
        and _layout(row.sources[0])
    )


def _case(index, row, root, capture):
    import numpy as np

    from tests.conformance.cases import Case

    from . import execution

    source = row.sources[0]
    # Never substitute the OpenGL 4.50 replay, inject host sizes or rename
    # a stage input to make an incompatible native program run on Vulkan.
    if source != lowering.vulkan_glsl(source) or source != validators.host_sized_glsl(
        source
    ):
        return None, "the native GLSL probe requires a source change"
    diagnostics = []
    assembly = execution.as_spirv("glsl", source, diagnostics=diagnostics)
    if not assembly:
        return None, "glslang emitted no native SPIR-V: " + "\n".join(diagnostics)[:350]
    identity = f"glsl-{index}"
    path = root / f"{identity}.spvasm"
    path.write_text(assembly)
    inputs, initial = shared._inputs(opencl_from_gles._inputs(source), row.feature.name)

    def check(_, words):
        matched = bool(shared._expected(row.feature, words))
        capture[identity] = words.copy(), matched
        return matched, {}

    return (
        Case(
            id=identity,
            cls="coverage",
            title=identity,
            rule="native GLSL scalar result",
            inputs=inputs,
            out_dtype=np.uint32,
            out_count=execution.THREADS,
            out_init=initial[: execution.THREADS],
            check=check,
            group=1,
            threads=execution.THREADS,
            src=path,
            lang="spirv",
        ),
        "",
    )


def _receipt(record, capture):
    """A device, its exact readback, and both guards belong to the same invocation."""
    from . import execution

    run = record.get("execution") or {}
    if not (
        record.get("runtime") == run.get("runtime") == DEVICES[0]
        and record.get("route") == "reference"
        and record.get("config") == "strict"
        and record.get("target") == "spirv"
        and run.get("status") == "executed"
        and run.get("device")
    ):
        reason = record.get("outcome", "missing readback")
        message = f"native GLSL did not run ({reason})"
        if detail := execution._quoted(record):
            message += "\n" + detail
        return {"unrun": message}
    version = run["device"]
    if (
        record.get("inputUnchanged") is False
        or record.get("outputGuardIntact") is False
    ):
        return {"version": version, "wrong": execution._BROKEN["memory-corruption"]}
    words, matched = capture.get(record.get("case"), (None, None))
    if not (
        words is not None
        and record.get("inputUnchanged") is True
        and record.get("outputGuardIntact") is True
        and record.get("numericalMatch") is matched
        and record.get("outcome") == ("preserved" if matched else "diverged")
    ):
        return {"unrun": "incomplete native GLSL readback"}
    # The common comparator independently checks each word and reports
    # the first differing lane, including a mismatch on the reference.
    return {"version": version, "words": words.tolist(), "matched": matched}


def _references(batch, path, selection):
    from tests.conformance import runner

    cases, results, indices, capture = [], {}, {}, {}
    for index, row in batch:
        case, reason = _case(index, row, path, capture)
        if case is None:
            results[index] = {"unrun": reason}
        else:
            cases.append(case)
            indices[case.id] = index
    if cases:
        for record in runner.run_suite(
            cases, ["spirv"], ["strict"], selection, path, reference=True
        ):
            results[indices[record["case"]]] = _receipt(record, capture)
    return results


def run(items, root):
    from tests.conformance import runner

    if not lowering.can_lower("glsl"):
        for index, row in items:
            yield index, replace(
                row, unrun=f"on {DEVICES[0]}, glslang or spirv-dis is unavailable"
            )
        return
    selection = runner.select_runtimes(DEVICES[0], ["spirv"])
    if not any(provision.available for _, provision in selection["spirv"]):
        for index, row in items:
            yield index, replace(row, unrun=f"on {DEVICES[0]}, lavapipe is unavailable")
        return
    for start in range(0, len(items), 48):
        batch = items[start : start + 48]
        path = root / str(start)
        path.mkdir(parents=True)
        native = _references(batch, path, selection)
        yield from compare(batch, native, path, DEVICES)


def compare(batch, native, path, devices):
    """Only submit translations after independent, guarded native readbacks."""
    jobs = []
    for index, row in batch:
        record = native.get(index, {})
        if reason := opencl_from_gles._unverified(row, record, devices=devices):
            yield index, replace(row, unrun=reason)
        elif record.get("matched") is not True:
            yield index, replace(
                row, unrun=f"on {devices[0]}, native GLSL check did not pass"
            )
        else:
            job = {
                "translation": row.sources[1],
                "inputs": opencl_from_gles._inputs(row.sources[0]),
            }
            jobs.append((index, row.feature.name, "", job))
    if jobs:
        replies = opencl_compute._batch((path / "opencl", jobs))
        rows = dict(batch)
        for i, *_ in jobs:
            yield i, shared.judge(rows[i], native[i], replies.get(i, {}), devices)
