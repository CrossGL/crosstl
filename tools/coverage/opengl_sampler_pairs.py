"""Check the original one-output fragment and an independent image with UV gradients."""

from __future__ import annotations

import ctypes
import re
from contextlib import ExitStack

from . import gles_draw
from . import gles_fragment_textures as texture
from . import gles_fragments
from .model import DIRECTIONS

RUNTIME = "opengl-llvmpipe"
NOT_SELECTED = "the desktop sampler comparison requires OpenGL"
_LAYOUT = "sampler2D at unit 8 with five RGBA32F levels"
LAYOUT = f"{_LAYOUT}, one fragment writing storage slot 1 from slot 0, and a separate guarded 4x4 gradient draw"
_U, _I, _F = ctypes.c_uint, ctypes.c_int, ctypes.c_float
_SIZE, _PTR = ctypes.c_ssize_t, ctypes.c_void_p
_STORAGE = 0x90D2
_SIDE = gles_draw.SIDE


def supports(feature):
    return feature.group == "texture-functions" and texture.accepts(feature, pair=True)


def direct(row):
    return (
        row.feature.language == "glsl"
        and row.direction in DIRECTIONS
        and not (
            row.into
            or row.reference
            or row.partner_target
            or row.storage_format
            or row.storage_offset
        )
        and supports(row.feature)
    )


def accepts(row):
    if not direct(row) or len(row.sources) != 2 or len(row.sampler_colors) != 2:
        return False
    versions = (
        ("#version 430 core", "#version 420 core")
        if row.direction == "output"
        else ("#version 460",) * 2
    )
    return all(
        native.startswith("#version 460\n") and translated.startswith(version + "\n")
        for (native, translated), version in zip(
            (row.sources, row.sampler_colors), versions
        )
    )


# The independent CrossGL output uses separate OpenGL and Vulkan bindings.
# Recognize only the emitted directives. Do not preprocess or rewrite a shader
# before running it, or let macros change the bounded subscripts below.
_STORAGE_HEADER = """#version 430 core
#ifdef VULKAN
#define CROSSGL_BINDING(s, vulkan, opengl) set = s, binding = vulkan
#else
#define CROSSGL_BINDING(s, vulkan, opengl) binding = opengl
#endif
"""
_GRADIENT_HEADER = """#version 420 core
#if defined(GL_SPIRV) || defined(VULKAN)
#if !defined(GL_ES) && __VERSION__ < 410
#extension GL_ARB_separate_shader_objects : require
#endif
#define CROSSGL_LOCATION(n) layout(location = n)
#else
#define CROSSGL_LOCATION(n)
#endif
"""


def _shape(text, *, gradient, output=False):
    """Only these two layouts have slots, extents and invocation counts known to the host."""
    text = text.replace("precision highp sampler2D;", "", 1)
    binding = r"binding = 8"
    if output:
        header = _GRADIENT_HEADER if gradient else _STORAGE_HEADER
        if not text.startswith(header) or "#" in text[len(header) :]:
            return False
        binding = r"binding = 0" if gradient else r"CROSSGL_BINDING\(0, 2, 0\)"
    text, count = re.subn(
        rf"layout\({binding}\) uniform (?:highp )?sampler2D u0;", "", text, count=1
    )
    if not count or len(re.findall(r"layout\(location = 0\) out vec4 \w+;", text)) != 1:
        return False
    text = text.replace("uint i = 0u;", "", 1)
    if gradient:
        location = "CROSSGL_LOCATION(0)" if output else "layout(location = 0)"
        declaration = f"{location} in vec2 uv;"
        if declaration not in text:
            return False
        text = text.replace(declaration, "", 1)
    else:
        for slot, field in enumerate(("float fin", "vec4 outp")):
            name = ("finBuffer", "outpBuffer")[slot] if output else f"B{slot}"
            block = rf"layout\(std430, binding = {slot}\) buffer {name} {{\s*{field}\[\];\s*}}(?: b{slot})?;"
            text, count = re.subn(block, "", text, count=1)
            if not count:
                return False
        # The original always addresses the first vector. Leave enough space for
        # adjacent-write controls and never run an unbounded subscript.
        text = re.sub(r"\[(?:\(?i(?: \+ [012]u)?\)?)\]", "", text)
    return len(re.findall(r"\bout\b", text)) == 1 and not re.search(
        r"\[|\b(?:i|uniform|buffer|in|inout|shared|atomic\w*|sampler\w*|image\w*|gl_SampleMask|for|while|do)\b",
        text,
    )


def _contents(gl, buffer, size):
    gl("glBindBuffer", None, _U, _U)(_STORAGE, buffer)
    pointer = gl("glMapBufferRange", _PTR, _U, _SIZE, _SIZE, _U)(_STORAGE, 0, size, 1)
    if not pointer:
        raise RuntimeError("unable to read fragment storage")
    try:
        return ctypes.string_at(pointer, size)
    finally:
        if not gl("glUnmapBuffer", ctypes.c_ubyte, _U)(_STORAGE):
            raise RuntimeError("fragment storage mapping failed")


def _original(driver, source, name, generated=False):
    """One triangle over a single-sample 1x1 viewport has just one writer for outp[0]."""
    import numpy as np

    from . import execution

    gl = driver._gl
    with ExitStack() as stack:
        gles_draw.prepare(driver, stack)
        program, reverse = gles_fragments._program(driver, stack, source, name)
        texture.bind(driver, stack, program, generated)
        locations = gles_draw.targets(driver, stack, 1)
        gl("glViewport", None, _I, _I, _I, _I)(2, 3, 1, 1)
        bind = gl("glBindBuffer", None, _U, _U)
        assign = gl("glBindBufferBase", None, _U, _U, _U)
        allocate = gl("glBufferData", None, _U, _SIZE, _PTR, _U)
        # Deleting the temporary buffers restores empty generic and indexed bindings.
        state = _I()
        gl("glGetIntegerv", None, _U, _PTR)(0x90D3, ctypes.byref(state))
        if state.value:
            raise RuntimeError("fragment storage requires an idle buffer binding")
        for slot in (0, 1):
            gl("glGetIntegeri_v", None, _U, _U, _PTR)(0x90D3, slot, ctypes.byref(state))
            if state.value:
                raise RuntimeError(f"fragment storage binding {slot} is busy")
        buffers = [gles_draw.new(gl, stack, "Buffers") for _ in range(2)]
        for frame, (x, y, q) in enumerate(((5.5, 12.5, 2.0), (13.5, 3.5, 4.0))):
            texture.upload(driver, frame)
            coords = np.full(64, -33.0, np.float32)
            coords[:3] = (x / 16, y / 16, q)
            output = np.full(64, -431.0, np.float32)
            for slot, data in enumerate((coords, output)):
                bind(_STORAGE, buffers[slot])
                allocate(_STORAGE, data.nbytes, data.ctypes.data, 0x88E8)
                assign(_STORAGE, slot, buffers[slot])
            clear = (-8.0, -7.0, -6.0, -5.0)
            gl("glClearBufferfv", None, _U, _I, _PTR)(0x1800, 0, (_F * 4)(*clear))
            gl("glUniform1i", None, _I, _I)(reverse, frame)
            gl("glDrawArrays", None, _U, _I, _I)(4, 0, 3)
            # Make shader stores visible to the host mapping before reusing either buffer.
            gl("glMemoryBarrier", None, _U)(0x200 | 0x2000)
            pixels = np.full((_SIDE, _SIDE, 4), np.nan, np.float32)
            gl("glReadBuffer", None, _U)(locations[0])
            gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)(
                0, 0, _SIDE, _SIDE, 0x1908, 0x1406, pixels.ctypes.data
            )
            expected = np.full_like(pixels, clear)
            expected[3, 2] = 0.0
            # Constant UVs select the base level. The original uses a zero offset.
            divisor = q if "Proj" in name else 1.0
            texel = int(y / divisor) * 16 + int(x / divisor)
            output[:4] = frame * 8192 + 4 * texel + np.arange(1, 5)
            read = _contents(gl, buffers[0], coords.nbytes)
            written = _contents(gl, buffers[1], output.nbytes)
            if error := gl("glGetError", _U)():
                raise RuntimeError(hex(error))
            if read != coords.tobytes() or written[16:] != output[4:].tobytes():
                return execution._BROKEN["memory-corruption"]
            if (
                written[:16] != output[:4].tobytes()
                or pixels.tobytes() != expected.tobytes()
            ):
                return f"{execution.DIVERGED}\nThe single fragment or its stored sample differs on draw {frame}."
    return ""


def compare(driver, source, gradient, name, output=False):
    from . import execution

    if not _shape(source, gradient=False, output=output) or not _shape(
        gradient, gradient=True, output=output
    ):
        return {"unrun": "unexpected fragment sampler layout"}
    try:
        import numpy as np

        wrong = _original(driver, source, name, output)
        if error := driver._gl("glGetError", _U)():
            raise RuntimeError(hex(error))
        if wrong:
            return {"wrong": wrong}
        actual = gles_fragments._read(driver, gradient, name, output)
        expected = gles_fragments._expected(name)
    except (ImportError, ValueError, RuntimeError) as error:
        return {"unrun": f"sampler draw failed\n{str(error)[:400]}"}
    different = actual.view(np.uint32) != expected.view(np.uint32)
    if different.any():
        frame, _, y, x, lane = np.argwhere(different)[0]
        return {
            "wrong": (
                f"{execution.DIVERGED}\nGradient draw {frame}, pixel ({x}, {y}), channel {lane} differs."
            )
        }
    return {"matched": True, "gradient": True}


def _passed(reply):
    return (
        isinstance(reply, dict)
        and len(reply) == 2
        and reply.get("matched") is True
        and reply.get("gradient") is True
    )


def draw(driver, job):
    """Never dispatch the translation after a missing or failed reference."""
    replies = []
    for index, (source, gradient) in enumerate(
        zip(job["sources"], job["gradients"], strict=True)
    ):
        reply = compare(
            driver, source, gradient, job["feature"], bool(index and job["output"])
        )
        replies.append(reply)
        if not _passed(reply):
            break
    return replies


def comparison(replies):
    """Require both the single writer and the gradient, on both sides."""
    from . import execution

    if not isinstance(replies, list) or len(replies) not in (1, 2):
        return {}
    for index, reply in enumerate(replies):
        if _passed(reply):
            continue
        if not isinstance(reply, dict) or index + 1 != len(replies):
            return {}
        if set(reply) == {"unrun"} and isinstance(reply["unrun"], str):
            return reply
        if set(reply) != {"wrong"} or not isinstance(reply["wrong"], str):
            return {}
        corruption = reply["wrong"] == execution._BROKEN["memory-corruption"]
        header, _, detail = reply["wrong"].partition("\n")
        if not corruption and not (header == execution.DIVERGED and detail.strip()):
            return {}
        if index:
            return reply
        if corruption:
            return {"unrun": "its native probe changed an input or the output guard"}
        return {
            "unrun": f"its native probe diverged from the expected output\n{detail}"
        }
    return {"matched": True} if len(replies) == 2 else {}
