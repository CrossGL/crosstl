"""A four-sample GL resolve matching the unmodified WebGL 2 centroid fragment."""

import ctypes as ct
import re

from . import gles_qualifiers, gles_samples, webgl

_U, _I, _P = ct.c_uint, ct.c_int, ct.c_void_p
_CLEAR = (0.0, 0.0, 0.0, 0.0)

_LOCATION = """#if defined(GL_SPIRV) || defined(VULKAN)
#if !defined(GL_ES) && __VERSION__ < 410
#extension GL_ARB_separate_shader_objects : require
#endif
#define CROSSGL_LOCATION(n) layout(location = n)
#else
#define CROSSGL_LOCATION(n)
#endif
"""


def qualified(source, *, translated_webgl=False):
    """Both the linked varying and its use in main must be centroid inputs."""
    # No driver-specific preprocessing apart from the standard location header.
    if "#" in source.partition("\n")[2].replace(_LOCATION, "", 1):
        return False
    try:
        tree = gles_qualifiers.intermediate_tree(source, "frag")
    except RuntimeError:
        return False
    body, end, interface = tree.partition("\n0:?   Linker Objects\n")
    if not end or tree.count("Shader version:") != 1:
        return False
    functions = re.split(r"(?m)^\d+:\d+  Function Definition: ", body)
    mains = [f for f in functions[1:] if f.startswith("main( ( global void)\n")]
    es320 = source.startswith("#version 320 es\n")
    if es320 or translated_webgl:
        version = 320 if es320 else 300
        if f"Shader version: {version}" not in tree.splitlines():
            return False
    precision = "highp " if es320 or source.startswith("#version 300 es\n") else ""
    location = "layout( location=0)" if es320 else ""
    name = "cgl_location_0" if translated_webgl else "uv"
    varying = f"'{name}' ({location} centroid smooth in {precision}2-component vector of float)"
    return len(mains) == 1 and varying in mains[0] and varying in interface


def _positions(gl):
    if gles_samples._integer(gl, 0x80A9) != 4:
        return False
    position = gl("glGetMultisamplefv", None, _U, _U, _P)
    points = set()
    for index in range(4):
        xy = (ct.c_float * 2)()
        position(0x8E50, index, xy)
        points.add(tuple(xy))
    # Only (3/8, 1/8) falls inside x+y<3.625 on the partial diagonal.
    return points == {(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)}


def draw(gl, context, vertex, vao, stack, own):
    from . import webgl_pair_draw as host

    def target(samples):
        color = own(
            context.renderbuffer((6, 6), components=4, samples=samples, dtype="f4")
        )
        host._framebuffer(gl, [color], stack, _CLEAR)
        return gles_samples._integer(gl, 0x8CA6)

    single = target(0)
    multi = target(4)
    if not _positions(gl):
        return {"unrun": "unverified four-sample positions"}
    bind = gl("glBindFramebuffer", None, _U, _U)
    clear = gl("glClearBufferfv", None, _U, _I, _P)
    blit = gl("glBlitFramebuffer", None, *([_I] * 8), _U, _U)
    context.viewport = (0, 0, 4, 4)

    def resolve(array):
        bind(host._FRAMEBUFFER, multi)
        clear(0x1800, 0, (ct.c_float * 4)(*_CLEAR))
        array.render(vertices=3)
        bind(0x8CA9, single)  # DRAW_FRAMEBUFFER
        clear(0x1800, 0, (ct.c_float * 4)(*host._SENTINEL))
        blit(0, 0, 6, 6, 0, 0, 6, 6, 0x4000, 0x2600)
        bind(host._FRAMEBUFFER, single)
        return host._pixels(gl, _CLEAR)

    # Establish the edge coverage and resolve on this context independently
    # of the translation. A broken control cannot establish a shader defect.
    fragment = host._control(vertex.splitlines()[0], "centroid-interpolation")
    control = own(context.program(vertex_shader=vertex, fragment_shader=fragment))
    if resolve(own(context.vertex_array(control, []))) != list(
        webgl._pixels("centroid-interpolation")
    ):
        return {"unrun": "inconclusive partial-pixel centroid control"}
    return {"values": resolve(vao), "centroid": True}


def missing(row, pair):
    """Readbacks can agree accidentally if a compiler dropped the qualifier."""
    from . import webgl_from_gles
    from .webgl_pair_draw import profiles

    reverse = webgl_from_gles.accepts(row)
    if not reverse and not profiles(row):
        return "unverified centroid shader profiles"
    if not qualified(row.sources[0]):
        return "cannot verify the centroid input of the native probe"
    if not qualified(row.sources[1], translated_webgl=reverse):
        return "cannot verify the centroid input of the translation"
    for record in pair if reverse else pair[1:]:
        if record.get("centroid") is not True:
            return record.get("unrun") or "missing four-sample partial-pixel control"
    return None
