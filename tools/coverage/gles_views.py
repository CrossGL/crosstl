"""Layered images, multiview draws and indexed viewports on the active ES context."""

import ctypes

from . import gles_draw

_U, _I, _F, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_void_p
_FRAMEBUFFER, _COLOR0, _COMPLETE = 0x8D40, 0x8CE0, 0x8CD5
_ARRAY, _RGBA32F = 0x8C1A, 0x8814
_VIEWPORT_ARRAY = b"GL_OES_viewport_array"
_MULTIVIEW = b"GL_OVR_multiview2"
LAYERED = {"layer", "view-index"}
LAYERS = 4  # two active slices between two untouched guard slices
PROBES = dict.fromkeys(("layer", "view-index", "viewport-index"), "graphics")


def prepare(driver, stack, name):
    """Check extensions and save indexed viewports before glViewport sets them all."""
    extensions = (driver.glGetString(0x1F03) or b"").split()
    if name == "view-index" and _MULTIVIEW not in extensions:
        raise RuntimeError("GL_OVR_multiview2 is unavailable")
    if _VIEWPORT_ARRAY not in extensions:
        if name == "viewport-index":
            raise RuntimeError("GL_OES_viewport_array is unavailable")
        return
    gl = driver._gl
    count = _I()
    gl("glGetIntegerv", None, _U, _PTR)(0x825B, ctypes.byref(count))
    if count.value < 3:
        raise RuntimeError("expected at least three indexed viewports")
    get = gl("glGetFloati_vOES", None, _U, _U, _PTR)
    previous = ((_F * 4) * count.value)()
    for index, viewport in enumerate(previous):
        get(0x0BA2, index, viewport)
    if gl("glGetError", _U)():
        raise RuntimeError("could not save indexed viewports")
    stack.callback(
        gl("glViewportArrayvOES", None, _U, _I, _PTR), 0, count.value, previous
    )


def geometry(name, qualifier):
    """Route the two orientations to distinct nonzero slots."""
    viewport = name == "viewport-index"
    builtin = "gl_ViewportIndex" if viewport else "gl_Layer"
    return f"""#version 320 es
{'#extension GL_OES_viewport_array : require' if viewport else ''}
precision highp float;
precision highp int;
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
uniform bool reverse;
{qualifier}out vec2 uv;
void main() {{
    for (int i = 0; i < 3; ++i) {{
        gl_Position = gl_in[i].gl_Position;
        uv = gl_Position.xy * 0.5 + 0.5;
        {builtin} = reverse ? 2 : 1;
        EmitVertex();
    }}
    EndPrimitive();
}}
"""


def narrow_second(gl):
    """A 2×4 rectangle distinguishes index 2 from the 4×4 default viewport."""
    gl("glViewportIndexedfOES", None, _U, _F, _F, _F, _F)(2, 2, 1, 2, 4)


def targets(driver, stack):
    gl = driver._gl
    bound = _I()
    gl("glGetIntegerv", None, _U, _PTR)(0x8C1D, ctypes.byref(bound))
    if bound.value:
        raise RuntimeError("layered draw requires an idle texture array binding")
    gl("glBindVertexArray", None, _U)(gles_draw.new(gl, stack, "VertexArrays"))
    gl("glBindFramebuffer", None, _U, _U)(
        _FRAMEBUFFER, gles_draw.new(gl, stack, "Framebuffers")
    )
    texture = gles_draw.new(gl, stack, "Textures")
    gl("glBindTexture", None, _U, _U)(_ARRAY, texture)
    gl("glTexStorage3D", None, _U, _I, _U, _I, _I, _I)(
        _ARRAY, 1, _RGBA32F, gles_draw.SIDE, gles_draw.SIDE, LAYERS
    )
    return texture, (_COLOR0,) * LAYERS


def _check(gl):
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != _COMPLETE:
        raise RuntimeError("layered RGBA32F framebuffer incomplete")


def select(gl, texture, index):
    gl("glFramebufferTextureLayer", None, _U, _U, _U, _I, _I)(
        _FRAMEBUFFER, _COLOR0, texture, 0, index
    )
    _check(gl)


def attach(gl, texture, name):
    if name == "view-index":
        # Logical views 0 and 1 write physical layers 1 and 2.
        gl("glFramebufferTextureMultiviewOVR", None, _U, _U, _U, _I, _I, _I)(
            _FRAMEBUFFER, _COLOR0, texture, 0, 1, 2
        )
    else:
        gl("glFramebufferTexture", None, _U, _U, _U, _I)(
            _FRAMEBUFFER, _COLOR0, texture, 0
        )
    _check(gl)


def expected(frame, name, reverse, u, v):
    if name == "viewport-index":
        if reverse:
            pixels = frame[0, 1:-1, 2:-2]
            pixels[..., 0] = (0.25, 0.75)
            pixels[..., 1] = v[:, :2]
        else:
            pixels = frame[0, 1:-1, 1:-1]
            pixels[..., 0], pixels[..., 1] = u, v
        pixels[..., 2:] = (1 + reverse, 1)
        return
    for layer in ((1, 2) if name == "view-index" else (1 + reverse,)):
        pixels = frame[layer, 1:-1, 1:-1]
        pixels[..., 0], pixels[..., 1] = u, v
        pixels[..., 2:] = (layer - 1 if name == "view-index" else layer, 1)
