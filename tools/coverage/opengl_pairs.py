"""Measure counters and fragment samplers in their own API on both sides of a GLSL ↔ GLSL ES translation."""

from __future__ import annotations

from dataclasses import replace

from . import gles_compute, gles_counters, gles_fences, glsl_fences
from . import opengl_sampler_pairs as samplers
from .model import PAIR, Param, Signature, Type

DEVICES = {"glsl": "opengl-llvmpipe", "gles": gles_compute.RUNTIME}
_VERSIONS = {
    "glsl": {"#version 460", "#version 450 core"},
    "gles": {"#version 320 es", "#version 310 es"},
}
_SIGNATURE = Signature(Type("uint"), (Param(Type.other("atomic_uint")),))
NOT_SELECTED = "the comparison requires both OpenGL and OpenGL ES"
_LAYOUT = "one 4-byte counter at binding 0, offset 0 and storage bindings 0 and 1"


def device(source: str, target: str) -> str:
    return f"{DEVICES[source]}-to-{DEVICES[target]}"


def counter_fence(feature):
    return feature.name == gles_fences.COUNTER and glsl_fences.applies(feature)


def applies(row):
    """Select only comparisons with a native host for each API."""
    return (
        row.direction == PAIR
        and row.feature.language in DEVICES
        and row.into in DEVICES
        and row.feature.language != row.into
        and (
            row.feature.name in gles_counters.PROBES
            or row.feature.name == gles_fences.COUNTER
            or bool(row.sampler_colors)
            or samplers.supports(row.feature)
        )
    )


def label(row):
    if counter_fence(row.feature):
        return "atomic counter fences"
    return "fragment samplers" if row.feature.stage == "fragment" else "atomic counters"


def _schedule(row, side):
    from . import linking

    language = (row.feature.language, row.into)[side]
    return gles_fences.counter_schedule(
        linking.prepared(language, "compute", row.sources[side]),
        linking.prepared(language, "compute", row.companion_sources[side]),
        language,
        native=not side,
    )


def _exchange(row):
    """Require a separately translated exchange in the original profile of each shader."""
    return (
        counter_fence(row.feature)
        and not row.sampler_colors
        and len(row.companion_sources) == 2
        and all(
            a.partition("\n")[0] == b.partition("\n")[0]
            for a, b in zip(row.sources, row.companion_sources)
        )
        and _schedule(row, 0) == "ordered"
    )


def accepts(row):
    feature = row.feature
    return (
        feature.category == "function"
        and feature.crossgl == feature.name
        and not (
            feature.target
            or feature.spelling
            or feature.extension
            or feature.counterpart
            or row.reference
            or row.partner_target
            or row.storage_offset
            or row.storage_format
        )
        and all(
            text.partition("\n")[0] in _VERSIONS[language]
            for text, language in zip(
                row.sources, (feature.language, row.into), strict=True
            )
        )
        and (
            (
                feature.stage == "compute"
                and not row.sampler_colors
                and feature.name in gles_counters.PROBES
                and feature.group == "atomic-counter-functions"
                and feature.signature == _SIGNATURE
                and gles_compute.accepts(row)
            )
            or _exchange(row)
            or (
                samplers.supports(feature)
                and len(row.sampler_colors) == 2
                and all(
                    a.partition("\n")[0] == b.partition("\n")[0]
                    for a, b in zip(row.sources, row.sampler_colors)
                )
            )
        )
    )


def expand(runtimes):
    """Recognize both recorded orders on single-feature replay."""
    ids = list(DEVICES.values())
    orders = {"-to-".join(pair): ",".join(pair) for pair in (ids, ids[::-1])}
    return ",".join(orders.get(token, token) for token in runtimes.split(","))


def capture(driver, job, api):
    """Attach to the current context. A standalone ModernGL context would silently use desktop GL."""
    from . import execution, linking

    language, name = job["language"], job["gl_pair"]
    identity = driver.identity(api)
    version = driver.glGetString(linking._GL_VERSION)
    renderer = driver.glGetString(linking._GL_RENDERER)
    if (
        identity != DEVICES[language]
        or not version
        or not renderer
        or version.startswith(b"OpenGL ES") != (language == "gles")
    ):
        return {"unrun": f"missing {DEVICES[language]} context"}
    metadata = f"{identity} ({version.decode(errors='replace')}, {renderer.decode(errors='replace')})"
    source = job["source"]
    metadata += " " + source.partition("\n")[0]
    if job["lowered"]:
        metadata += " replay of " + job["version"]
    context = {"device": identity, "context": metadata}
    gradient = job.get("gradient")
    fence = name == gles_fences.COUNTER
    if fence:
        exchange, native = job.get("exchange"), job.get("native")
        unknown = {"unrun": "unexpected counter synchronization schedule"}
        if gradient or not exchange or type(native) is not bool:
            return unknown
        schedule = gles_fences.counter_schedule(
            source, exchange, language, native=native
        )
        if not schedule:
            return unknown
        if schedule != "ordered":
            try:
                if gles_fences.confirms_omission(exchange, schedule):
                    return {**context, "omitted": schedule}
            except RuntimeError as error:
                return {"unrun": str(error)}
            return unknown
    elif not gradient and (
        not gles_compute._interface(source, 1)
        or gles_compute._extra_resources(source, name)
    ):
        return {"unrun": "unexpected counter dispatch or resource layout"}
    stage = "fragment" if gradient else "compute"
    companion = exchange if fence else gradient
    for program in (source, companion) if companion else (source,):
        compiled = driver.link(linking.SHADER_TYPES[stage], program)
        if compiled["status"] != "linked":
            reason = linking._said(compiled)
            if job["lowered"]:
                return {"unrun": "lower-version replay " + reason}
            if fence:
                return {"unrun": reason}
            return {**context, "wrong": reason}
    if gradient:
        return {**context, **samplers.compare(driver, source, gradient, name)}
    try:
        import moderngl
    except ImportError as error:
        return {"unrun": str(error)}
    try:
        if fence:
            detail = gles_fences.counter_difference(
                moderngl.get_context(), driver, source, exchange, native=native
            )
            return {
                **context,
                **(
                    {"wrong": detail} if detail else {"matched": True, "exchange": True}
                ),
            }
        detail = gles_counters.difference(moderngl.get_context(), driver, source, name)
    except gles_compute._UniformMismatch as error:
        detail = f"{execution.REBOUND}\n{error}"
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"counter execution failed\n{str(error)[:400]}"}
    return {**context, **({"wrong": detail} if detail else {"matched": True})}


def _counter_evidence(record):
    from . import execution

    keys = record.keys() - {"context", "device"}
    if keys == {"matched", "exchange"}:
        return record["matched"] is True and record["exchange"] is True
    return keys == {"wrong"} and record["wrong"] in (
        execution._BROKEN["memory-corruption"],
        f"{execution.DIVERGED}\n{gles_fences.RAW_MISMATCH}",
        f"{execution.DIVERGED}\n{gles_fences.MISMATCH}",
    )


def _compare(row, source, target):
    from . import execution

    fence = counter_fence(row.feature)
    runtime = device(row.feature.language, row.into)
    for native, record in ((True, source), (False, target)):
        expected = DEVICES[row.feature.language if native else row.into]
        reason = record.get("unrun")
        if not reason and record.get("device") == expected and record.get("context"):
            if fence and not native and (call := _schedule(row, 1)) != "ordered":
                if (
                    call
                    and set(record) == {"device", "context", "omitted"}
                    and record["omitted"] == call
                ):
                    loss = (
                        execution.LOST_BARRIER
                        if call == "barrier"
                        else execution.LOST_FENCE
                    )
                    return replace(
                        row,
                        outcome="wrong",
                        withheld=runtime,
                        detail=f"on {runtime}, the translation {loss}\n"
                        f"The native store and two-lane exchange passed. The translated exchange "
                        f"lacks {call}() in the glslang tree and was not dispatched.",
                    )
                return replace(
                    row, unrun=f"on {runtime}, conflicting counter fence evidence"
                )
            if fence and not _counter_evidence(record):
                return replace(
                    row, unrun=f"on {runtime}, incomplete counter fence evidence"
                )
            if (
                record.get("matched") is True
                and not record.get("wrong")
                and (row.feature.stage != "fragment" or record.get("gradient") is True)
            ):
                continue
            if not native and "matched" not in record and record.get("wrong"):
                return replace(
                    row,
                    outcome="wrong",
                    runtime=runtime,
                    detail=f"on {runtime}, the translation {record['wrong']}\n{source['context']} to {target['context']}",
                )
            reason = record.get("wrong")
            if fence and native and reason and "matched" not in record:
                if reason == execution._BROKEN["memory-corruption"]:
                    return replace(
                        row,
                        unrun=f"on {runtime}, its native probe changed an input or the output guard",
                    )
                if reason.startswith(execution.DIVERGED + "\n"):
                    return replace(
                        row,
                        unrun=f"on {runtime}, its native probe diverged from the expected output\n"
                        + reason.partition("\n")[2],
                    )
        side = "its native probe" if native else "the translation"
        return replace(
            row,
            unrun=f"on {runtime}, {side} did not pass the {label(row)} check\n{reason or 'missing readback'}",
        )
    layout = samplers.LAYOUT if row.feature.stage == "fragment" else _LAYOUT
    if fence:
        layout += ". Both original stores and two-lane exchanges passed. The translation widens memoryBarrierAtomicCounter() to memoryBarrier()."
    detail = f"{source['context']} to {target['context']} with {layout}"
    return replace(
        row, runtime=runtime, detail="\n".join(filter(None, (row.detail, detail)))
    )


def run(items, root):
    """Batch by API. Draw before any compute dispatch changes the fresh worker's raster state."""
    from . import linking

    records = {}
    for language, device in DEVICES.items():
        api = linking.CONTEXTS[language][0]
        jobs = []
        for index, row in sorted(
            items, key=lambda pair: pair[1].feature.stage == "compute"
        ):
            side = int(language == row.into)
            raw = row.sources[side]
            stage = row.feature.stage
            source = linking.prepared(language, stage, raw)
            gradient = (
                linking.prepared(language, stage, row.sampler_colors[side])
                if stage == "fragment"
                else ""
            )
            jobs.append(
                {
                    "id": index,
                    "language": language,
                    "gl_pair": row.feature.name,
                    "source": source,
                    "gradient": gradient,
                    "version": raw.partition("\n")[0],
                    "lowered": source != raw,
                }
            )
            if counter_fence(row.feature):
                jobs[-1].update(
                    native=not side,
                    exchange=linking.prepared(
                        language, stage, row.companion_sources[side]
                    ),
                )
        replies, context = linking._link_chunk(api, jobs, root / language)
        records[language] = replies if context == device else {}
    for index, row in items:
        yield index, _compare(
            row,
            records[row.feature.language].get(index, {}),
            records[row.into].get(index, {}),
        )
