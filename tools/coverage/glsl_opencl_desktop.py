"""Run the original desktop GLSL 4.60 scalar source on an explicit OpenGL device."""

from __future__ import annotations

import os
import re

from . import gles_compute
from . import gles_from_opencl as shared
from . import opencl_compute, opencl_from_gles, vulkan_to_opencl

DEVICES = ("opengl-llvmpipe", opencl_compute.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = vulkan_to_opencl.NOT_SELECTED
_GL_SHADING_LANGUAGE_VERSION = 0x8B8C


def selected(runtimes):
    """Vulkan stays the default. A desktop comparison is a distinct replay."""
    return (
        "available" not in runtimes
        and vulkan_to_opencl.RUNTIME not in runtimes
        and (
            RUNTIME in runtimes
            or (
                vulkan_to_opencl.DEVICES[0] not in runtimes
                and set(DEVICES).issubset(runtimes)
            )
        )
    )


def _version(text):
    match = re.match(r"^(\d+)\.(\d+)(?:\.\d+)?(?:\s|$)", text)
    return tuple(map(int, match.groups())) if match else (0, 0)


def capture(driver, identity, job):
    """Inside the EGL worker, check the live versions before submitting unchanged GLSL."""
    from . import execution, linking

    if identity != DEVICES[0]:
        return {"unrun": "no llvmpipe OpenGL context"}
    if os.getenv("MESA_GL_VERSION_OVERRIDE") or os.getenv("MESA_GLSL_VERSION_OVERRIDE"):
        return {"unrun": "cannot verify the OpenGL version with a Mesa override"}

    def text(name):
        return (driver.glGetString(name) or b"").decode(errors="replace")

    gl, glsl = text(linking._GL_VERSION), text(_GL_SHADING_LANGUAGE_VERSION)
    version = f"OpenGL {gl}, GLSL {glsl}"
    if _version(gl) < (4, 6) or _version(glsl) < (4, 60):
        return {"unrun": f"needs OpenGL 4.6 and GLSL 4.60, found {version}"}
    source = job["glsl_pocl"]
    name = job.get("feature")
    if not name or not vulkan_to_opencl._layout(source, name):
        return {"unrun": "unverified desktop GLSL layout"}
    linked = driver.link(linking.SHADER_TYPES["compute"], source)
    if linked["status"] != "linked":
        return {
            "unrun": (
                f"native shader {linked['status']} on {version}: {linked['log'][:400]}"
            )
        }
    try:
        import moderngl
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    inputs, initial = shared._inputs(opencl_from_gles._inputs(source), name)
    try:
        context = moderngl.get_context()
        if context.info.get("GL_VERSION") != gl or context.info.get(
            "GL_RENDERER"
        ) != text(linking._GL_RENDERER):
            return {"unrun": "the active context changed before dispatch"}
        reads, _ = gles_compute._readbacks(
            context,
            source,
            [buffer.tobytes() for buffer in inputs],
            initial.tobytes(),
            [None],
        )
    except (RuntimeError, moderngl.Error) as error:
        return {"unrun": str(error)}
    ((data, changed),) = reads
    words = np.frombuffer(data, np.uint32)
    if words.size != initial.size:
        return {"unrun": "incomplete desktop GLSL readback"}
    n = shared._count(name)
    if changed or not np.array_equal(words[n:], initial[n:]):
        return {"version": version, "wrong": execution._BROKEN["memory-corruption"]}
    return {"version": version, "words": words[:n].tolist()}


def run(items, root):
    from . import linking

    for start in range(0, len(items), 48):
        batch = items[start : start + 48]
        path = root / str(start)
        jobs = [
            {"id": i, "feature": row.feature.name, "glsl_pocl": row.sources[0]}
            for i, row in batch
        ]
        native, device = linking._link_chunk(
            linking.CONTEXTS["glsl"][0], jobs, path / "glsl"
        )
        if device != DEVICES[0]:
            native = {}
        for index, row in batch:
            record = native.get(index, {})
            if shared._complete(record, row.feature.name):
                record["matched"] = bool(shared._expected(row.feature, record["words"]))
        yield from vulkan_to_opencl.compare(batch, native, path, DEVICES)
