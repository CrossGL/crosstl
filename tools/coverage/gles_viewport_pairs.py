"""Compare the raw ES viewport extension with Vulkan's two indexed viewports."""

from __future__ import annotations

import ctypes
import re
from contextlib import ExitStack
from dataclasses import replace

from . import gles_compute, gles_draw, gles_fragments, gles_views, rustgpu, vulkan_draws
from .model import PAIR, Feature

NAME = "viewport-index"
_ES = gles_compute.RUNTIME
_VK = "vulkan-lavapipe"
DEVICES = (_ES, _VK)
_PARTNERS = {"glsl", "spirv", "hlsl", "slang", "rust"}
TO_VULKAN = "-to-".join(DEVICES)
NOT_SELECTED = "viewport comparisons require both Vulkan and OpenGL ES"
_RUNTIMES = {"-to-".join(ids): ",".join(ids) for ids in (DEVICES, DEVICES[::-1])}


def expand(selection):
    return ",".join(_RUNTIMES.get(key, key) for key in selection.split(","))


def runtime(source, target):
    if source == "gles" and target in _PARTNERS:
        return TO_VULKAN
    if target == "gles" and source in _PARTNERS:
        return "-to-".join(DEVICES[::-1])
    return ""


def _feature(language):
    return Feature(
        language,
        "graphics",
        NAME,
        None,
        group="BuiltIn.ViewportIndex",
        stage="fragment",
        target=rustgpu.DRAW_PROFILES[NAME] if language == "rust" else "",
    )


def accepts(row, partner=None):
    source, target = row.feature.language, row.into
    return (
        row.direction == PAIR
        and row.feature.name == NAME
        and not row.reference
        and not row.companion_sources
        and bool(runtime(source, target))
        and row.feature == _feature(source)
        and row.partner_target == _feature(target).target
        and (partner is None or partner == _feature(target))
    )


# Match vulkan_draw.vertex's two triangle pairs. Their clip-space X spans
# each local viewport. The UV still spans the full image. Unlike the direct
# ES test, indices 0 and 1 are drawn together into adjacent 2×4 rectangles.
_VERTEX = """#version 320 es
precision highp float;
const vec2 corners[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(0,1),
                               vec2(0,1), vec2(1,0), vec2(1,1));
void main() {
    vec2 p = corners[gl_VertexID % 6];
    if (gl_VertexID >= 6) p = p.yx;
    gl_Position = vec4(p * 2.0 - 1.0, -0.25, 1.0);
}
"""
_GEOMETRY = """#version 320 es
#extension GL_OES_viewport_array : require
precision highp float;
precision highp int;
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = UV_LOCATION) out vec2 uv;
void main() {
    int slot = gl_PrimitiveIDIn / 2;
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        gl_ViewportIndex = slot;
        uv = gl_Position.xy * 0.5 + 0.5;
        uv.x = (uv.x + float(slot)) * 0.5;
        EmitVertex();
    }
    EndPrimitive();
}
"""
_U, _I, _F, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_void_p
_CLEAR = (-11, -12, -13, -14)


def _read(driver, source, location, output):
    import numpy as np

    gl = driver._gl
    frame = np.full((gles_draw.SIDE, gles_draw.SIDE, 4), np.nan, dtype="<f4")
    with ExitStack() as stack:
        gles_views.prepare(driver, stack, NAME)
        gles_draw.prepare(driver, stack)
        for i in range(2):
            viewport = (1 + 2 * i, 1, 2, 4)
            gl("glViewportIndexedfOES", None, _U, _F, _F, _F, _F)(i, *viewport)
            actual = (_F * 4)()
            gl("glGetFloati_vOES", None, _U, _U, _PTR)(0x0BA2, i, actual)
            if tuple(actual) != viewport:
                raise RuntimeError(
                    "indexed ES viewport does not match the Vulkan rectangle"
                )
        geometry = _GEOMETRY.replace("UV_LOCATION", str(location))
        program = gles_draw.program(driver, stack, _VERTEX, source, geometry=geometry)
        if (
            gl("glGetFragDataLocation", _I, _U, ctypes.c_char_p)(
                program, output.encode()
            )
            != 0
        ):
            raise RuntimeError("expected active color at location 0")
        gl("glUseProgram", None, _U)(program)
        (color,) = gles_draw.targets(driver, stack, 1)
        gl("glClearBufferfv", None, _U, _I, _PTR)(0x1800, 0, (_F * 4)(*_CLEAR))
        gl("glDrawArrays", None, _U, _I, _I)(4, 0, 12)
        gl("glReadBuffer", None, _U)(color)
        gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)(
            0, 0, gles_draw.SIDE, gles_draw.SIDE, 0x1908, 0x1406, frame.ctypes.data
        )
        if gl("glGetError", _U)():
            raise RuntimeError("ES viewport readback failed")
    if gl("glGetError", _U)():
        raise RuntimeError("ES viewport cleanup failed")
    if not (np.all(frame[[0, -1]] == _CLEAR) and np.all(frame[:, [0, -1]] == _CLEAR)):
        raise RuntimeError("ES draw changed the clear border")
    return frame[1:-1, 1:-1].tobytes()


def capture(driver, api, job):
    """Read only the declared ES interface on the link worker's own context."""
    from . import linking

    version = driver.glGetString(linking._GL_VERSION) or b""
    if (
        api != "opengles"
        or driver.identity(api) != _ES
        or not version.startswith(b"OpenGL ES 3.2")
    ):
        return {"unrun": "requires OpenGL ES 3.2 on llvmpipe"}
    source = job["source"]
    location = job["location"]
    expected = f"layout(location = {location}) in vec2 uv;"
    # Normalize the location only for the direct host's layout check.
    # Link the original bytes and bind the expected TEXCOORD0 location.
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    outputs = gles_fragments._OUTPUT.findall(code)
    if (
        len(outputs) != 1
        or code.count("#") != 2
        or re.findall(r"\bgl_\w+", code) != ["gl_ViewportIndex"]
        or location not in (0, 5)
        or expected not in code
        or code.count("#extension GL_OES_viewport_array : require") != 1
        or not gles_fragments._shape(
            code.replace(expected, "layout(location = 0) in vec2 uv;"), NAME
        )
    ):
        return {"unrun": "unverified ES viewport interface"}
    linked = driver.link(linking.SHADER_TYPES["fragment"], source)
    if linked["status"] != "linked":
        return {"unrun": linking._said(linked)}
    try:
        data = _read(driver, source, location, outputs[0][1])
    except (RuntimeError, ValueError) as error:
        return {"unrun": str(error)}
    return {
        "device": _ES,
        "context": version.decode(errors="replace"),
        "pixels": data.hex(),
    }


def _vulkan(items, root):
    from tests.conformance import runtimes, vulkan_draw

    runtime = runtimes.RUNTIMES[_VK]
    device = runtimes.provision(runtime)
    if not device.available:
        return {i: {"unrun": device.reason} for i, _ in items}
    root.mkdir()
    vertex, reason = vulkan_draws._vertex(root, 0, NAME)
    if not vertex:
        return {i: {"unrun": reason} for i, _ in items}
    jobs, records = {}, {}
    for i, row in items:
        origin = row.feature.language
        index = int(origin == "gles")
        language = row.into if index else origin
        profile = row.rust_profile if language == "rust" else ""
        module, problem = vulkan_draws._module(
            root / f"module-{i}", language, row.sources[index], NAME, 0, profile
        )
        if not module:
            records[i] = {
                "unrun": "\n".join(
                    filter(None, (problem["outcome"], problem.get("message")))
                )
            }
            continue
        path = vulkan_draw.stage(
            root / f"draw-{i}",
            runtime,
            vertex,
            module.binary,
            module.symbol,
            1,
            vulkan_memory_model=profile in rustgpu.DRAW_FLAGS,
            geometry_shader=module.geometry,
            route=NAME,
        )
        jobs[path] = i
    if jobs:
        for path, event in zip(
            jobs, runtimes.execute(device, list(jobs), root), strict=True
        ):
            i = jobs[path]
            words = {}
            label = f"{i:05d}-viewport"
            observed = vulkan_draws._readback(path, event, label, words, NAME, runtime)
            if observed["outcome"] == "preserved":
                records[i] = {
                    "device": _VK,
                    "context": event["device"],
                    "pixels": words[label].tobytes().hex(),
                }
            else:
                records[i] = {
                    "unrun": "\n".join(
                        filter(
                            None,
                            (
                                observed["outcome"],
                                observed.get("message") or event.get("message"),
                            ),
                        )
                    )
                }
    return records


def _compare(row, es, vk):
    import numpy as np

    from . import execution

    records = ((_ES, es), (_VK, vk))
    if row.into == "gles":
        records = records[::-1]
    runtime = "-to-".join(key for key, _ in records)
    expected = vulkan_draws.expected(NAME)
    for role, (device, record) in zip(("its native probe", "the translation"), records):
        pixels = record.get("pixels", "")
        if (
            record.get("unrun")
            or record.get("device") != device
            or not record.get("context")
            or not isinstance(pixels, str)
            or not re.fullmatch(r"[0-9a-f]{512}", pixels)
        ):
            reason = record.get("unrun") or "missing viewport readback"
            return replace(
                row, unrun=f"on {runtime}, {role} did not run on {device}\n{reason}"
            )
        words = np.frombuffer(bytes.fromhex(pixels), dtype="<u4")
        changed = np.flatnonzero(words != expected)
        if len(changed):
            i = int(changed[0])
            fault = f"{len(changed)} output words differ. The first, word {i}, expected {expected[i]:#010x}, observed {words[i]:#010x}"
            if role == "its native probe":
                return replace(
                    row,
                    unrun=f"on {runtime}, its native probe diverged from the expected output\n{device}: {fault}",
                )
            return replace(
                row,
                outcome="wrong",
                runtime=runtime,
                detail=f"on {runtime}, the translation {execution.DIVERGED}\n{fault}",
            )
    note = f"{records[0][1]['context']} to {records[1][1]['context']}, indexed viewports 0 and 1"
    return replace(
        row,
        runtime=runtime,
        detail="\n".join(filter(None, (row.detail if row.linked else "", note))),
    )


def run(items, root):
    from . import linking

    jobs = [
        dict(
            id=i,
            es_viewport=True,
            source=row.sources[int(row.into == "gles")],
            location=vulkan_draws._uv_location(row.feature.language, "gles"),
        )
        for i, row in items
    ]
    es, context = linking._link_chunk("opengles", jobs, root / "es")
    if context != _ES:
        for i, row in items:
            yield i, replace(row, unrun=f"missing {_ES} context for indexed viewports")
        return
    vk = _vulkan(items, root / "vk")
    for i, row in items:
        yield i, _compare(row, es.get(i, {}), vk.get(i, {}))
