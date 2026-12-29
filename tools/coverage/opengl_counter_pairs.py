"""Measure OpenGL atomic counters in their own API on both sides of a GLSL ↔ GLSL ES translation."""

from __future__ import annotations

from dataclasses import replace

from . import gles_compute, gles_counters
from .model import PAIR, Param, Signature, Type

DEVICES = {"glsl": "opengl-llvmpipe", "gles": gles_compute.RUNTIME}
_VERSIONS = {
    "glsl": {"#version 460", "#version 450 core"},
    "gles": {"#version 320 es", "#version 310 es"},
}
_SIGNATURE = Signature(Type("uint"), (Param(Type.other("atomic_uint")),))
NOT_SELECTED = "the counter comparison requires both OpenGL and OpenGL ES"
_LAYOUT = "one 4-byte counter at binding 0, offset 0 and storage bindings 0 and 1"


def applies(row):
    """These are OpenGL atomic counters, not Vulkan storage-buffer atomics."""
    return (
        row.direction == PAIR
        and row.feature.name in gles_counters.PROBES
        and row.feature.language in DEVICES
        and row.into in DEVICES
        and row.feature.language != row.into
    )


def accepts(row):
    feature = row.feature
    return (
        feature.category == "function"
        and feature.group == "atomic-counter-functions"
        and feature.stage == "compute"
        and feature.signature == _SIGNATURE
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
        and gles_compute.accepts(row)
    )


def expand(runtimes):
    """Recognize both recorded orders on single-feature replay."""
    ids = list(DEVICES.values())
    orders = {"-to-".join(pair): ",".join(pair) for pair in (ids, ids[::-1])}
    return ",".join(orders.get(token, token) for token in runtimes.split(","))


def capture(driver, job, api):
    """Attach to the current context. A standalone ModernGL context would silently use desktop GL."""
    from . import execution, linking

    language, name = job["language"], job["counter"]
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
    if not gles_compute._interface(source, 1) or gles_compute._extra_resources(
        source, name
    ):
        return {"unrun": "unexpected counter dispatch or resource layout"}
    compiled = driver.link(linking.SHADER_TYPES["compute"], source)
    if compiled["status"] != "linked":
        reason = linking._said(compiled)
        if job["lowered"]:
            return {"unrun": "lower-version replay " + reason}
        return {**context, "wrong": reason}
    try:
        import moderngl
    except ImportError as error:
        return {"unrun": str(error)}
    try:
        detail = gles_counters.difference(moderngl.get_context(), driver, source, name)
    except gles_compute._UniformMismatch as error:
        detail = f"{execution.REBOUND}\n{error}"
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"counter execution failed\n{str(error)[:400]}"}
    return {**context, **({"wrong": detail} if detail else {"matched": True})}


def _compare(row, source, target):
    device = f"{DEVICES[row.feature.language]}-to-{DEVICES[row.into]}"
    for native, record in ((True, source), (False, target)):
        expected = DEVICES[row.feature.language if native else row.into]
        reason = record.get("unrun")
        if not reason and record.get("device") == expected and record.get("context"):
            if record.get("matched") is True and not record.get("wrong"):
                continue
            if not native and "matched" not in record and record.get("wrong"):
                return replace(
                    row,
                    outcome="wrong",
                    runtime=device,
                    detail=f"on {device}, the translation {record['wrong']}\n{source['context']} to {target['context']}",
                )
            reason = record.get("wrong")
        side = "its native probe" if native else "the translation"
        return replace(
            row,
            unrun=f"on {device}, {side} did not pass the counter check\n{reason or 'missing readback'}",
        )
    detail = f"{source['context']} to {target['context']} with {_LAYOUT}"
    return replace(
        row, runtime=device, detail="\n".join(filter(None, (row.detail, detail)))
    )


def run(items, root):
    """Batch three boundary cases per operation in one isolated worker per API."""
    from . import linking

    records = {}
    for language, device in DEVICES.items():
        api = linking.CONTEXTS[language][0]
        jobs = []
        for index, row in items:
            raw = row.sources[int(language == row.into)]
            source = linking.prepared(language, "compute", raw)
            jobs.append(
                {
                    "id": index,
                    "language": language,
                    "counter": row.feature.name,
                    "source": source,
                    "version": raw.partition("\n")[0],
                    "lowered": source != raw,
                }
            )
        replies, context = linking._link_chunk(api, jobs, root / language)
        records[language] = replies if context == device else {}
    for index, row in items:
        yield index, _compare(
            row,
            records[row.feature.language].get(index, {}),
            records[row.into].get(index, {}),
        )
