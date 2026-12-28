"""Read each multisampled ES fragment separately, including discarded samples."""

import ctypes

from . import gles_draw, gles_views

PROBES = dict.fromkeys(
    ("sample-index", "sample-interpolation", "sample-mask", "sample-mask-input"),
    "graphics",
)
CENTROID = {"centroid-interpolation", "interpolateAtCentroid"}
PARTIAL = CENTROID | {"sample-mask-input"}
PROBES.update(
    {
        "centroid-interpolation": "graphics",
        "interpolateAtCentroid": "function",
        "interpolateAtSample": "function",
    }
)
_SAMPLES = 4
_SIDE = gles_draw.SIDE
_U, _I, _F, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_void_p
_FRAMEBUFFER, _ATTACHMENT = 0x8D40, 0x8CE0
_MULTISAMPLE, _RGBA32F = 0x9100, 0x8814
_TRIANGLES, _COLOR = 4, 0x1800

# Use texelFetch to copy all four channels of one sample into an ordinary
# RGBA32F target. A framebuffer blit would average the very values we test.
_VERTEX = """#version 310 es
void main() {
    vec2 uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
"""
_FRAGMENT = """#version 310 es
precision highp float;
precision highp int;
layout(binding = 0) uniform highp sampler2DMS multisampled;
uniform int readSample;
layout(location = 0) out vec4 color;
void main() {
    color = texelFetch(multisampled, ivec2(gl_FragCoord.xy), readSample);
}
"""


def _check(gl):
    if error := gl("glGetError", _U)():
        raise RuntimeError(f"multisample readback failed with GL error {error:#x}")


def _integer(gl, key):
    value = _I()
    gl("glGetIntegerv", None, _U, _PTR)(key, ctypes.byref(value))
    return value.value


class Target:
    """A fixed four-sample framebuffer and an independent single-sample copy."""

    def __init__(self, driver, stack, name):
        gl = self.gl = driver._gl
        stack.callback(_check, gl)
        gles_views.prepare(driver, stack, name)
        gles_draw.prepare(driver, stack)
        enabled = gl("glIsEnabled", ctypes.c_ubyte, _U)
        if enabled(0x8E51) or enabled(0x8C36):
            raise RuntimeError("sample mask and forced sample shading must be disabled")
        active = gl("glActiveTexture", None, _U)
        stack.callback(active, _integer(gl, 0x84E0))
        active(0x84C0)
        if _integer(gl, 0x9104) or _integer(gl, 0x8919):
            raise RuntimeError("multisample copy requires an idle texture unit")
        self.copy = gles_draw.program(driver, stack, _VERTEX, _FRAGMENT)
        self.sample = gl("glGetUniformLocation", _I, _U, ctypes.c_char_p)(
            self.copy, b"readSample"
        )
        if self.sample < 0:
            raise RuntimeError("missing sample selector")
        gles_draw.targets(driver, stack, 1)
        self.single = _integer(gl, 0x8CA6)
        self.multi = gles_draw.new(gl, stack, "Framebuffers")
        gl("glBindFramebuffer", None, _U, _U)(_FRAMEBUFFER, self.multi)
        texture = gles_draw.new(gl, stack, "Textures")
        gl("glBindTexture", None, _U, _U)(_MULTISAMPLE, texture)
        gl("glTexStorage2DMultisample", None, _U, _I, _U, _I, _I, ctypes.c_ubyte)(
            _MULTISAMPLE, _SAMPLES, _RGBA32F, _SIDE, _SIDE, 1
        )
        gl("glFramebufferTexture2D", None, _U, _U, _U, _U, _I)(
            _FRAMEBUFFER, _ATTACHMENT, _MULTISAMPLE, texture, 0
        )
        if (
            gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != 0x8CD5
            or _integer(gl, 0x80A9) != _SAMPLES
        ):
            raise RuntimeError("four-sample RGBA32F target unavailable")
        self.positions = []
        position = gl("glGetMultisamplefv", None, _U, _U, _PTR)
        for index in range(_SAMPLES):
            xy = (_F * 2)()
            position(0x8E50, index, xy)
            self.positions.append(tuple(xy))
        _check(gl)

    def read(self, program, reverse, clear):
        import numpy as np

        gl = self.gl
        result = np.full((2, _SAMPLES, _SIDE, _SIDE, 4), np.nan, np.float32)
        bind = gl("glBindFramebuffer", None, _U, _U)
        use = gl("glUseProgram", None, _U)
        viewport = gl("glViewport", None, _I, _I, _I, _I)
        reset = gl("glClearBufferfv", None, _U, _I, _PTR)
        set_int = gl("glUniform1i", None, _I, _I)
        draw = gl("glDrawArrays", None, _U, _I, _I)
        read = gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)
        for orientation, frame in enumerate(result):
            bind(_FRAMEBUFFER, self.multi)
            viewport(1, 1, 4, 4)
            use(program)
            reset(_COLOR, 0, (_F * 4)(*clear))
            set_int(reverse, orientation)
            draw(_TRIANGLES, 0, 3)
            bind(_FRAMEBUFFER, self.single)
            use(self.copy)
            viewport(0, 0, _SIDE, _SIDE)
            for index, image in enumerate(frame):
                # Missing copy fragments must not inherit a previous sample.
                reset(_COLOR, 0, (_F * 4)(-51, -52, -53, -54))
                set_int(self.sample, index)
                draw(_TRIANGLES, 0, 3)
                read(0, 0, _SIDE, _SIDE, 0x1908, 0x1406, image.ctypes.data)
            _check(gl)
        return result


def _coverage(x, y, reverse, positions):
    # Opposite triangles expose partially covered pixels on both sides of
    # the diagonal. Avoid assumptions about the driver's edge tie-breaking.
    sums = [x + sx + y + sy for sx, sy in positions]
    edge = 4.375 if reverse else 3.625
    if edge in sums:
        raise RuntimeError("a sample falls exactly on the coverage edge")
    return [(value > edge) if reverse else (value < edge) for value in sums]


def expected(name, positions, clear):
    import numpy as np

    if (
        not positions
        or len(positions) != _SAMPLES
        or len(set(positions)) != _SAMPLES
        or any(not (0 <= value < 1) for point in positions for value in point)
    ):
        raise RuntimeError("unknown four-sample positions")
    if (
        name == "interpolateAtSample"
        and len({sx + 2 * sy for sx, sy in positions}) != _SAMPLES
    ):
        raise RuntimeError("sample interpolation requires distinct values")
    result = np.full((2, _SAMPLES, _SIDE, _SIDE, 4), clear, np.float32)
    bits = set()
    partial = set()
    for reverse, frame in enumerate(result):
        for y in range(4):
            for x in range(4):
                covered = (
                    _coverage(x, y, reverse, positions)
                    if name in PARTIAL
                    else [True] * _SAMPLES
                )
                if name in CENTROID and any(covered) and not all(covered):
                    # The pixel centre lies outside these triangles on the
                    # diagonal. A sole covered sample gives an exact centroid.
                    if sum(covered) != 1 or x + y != 3:
                        raise RuntimeError("ambiguous centroid for a partial pixel")
                    partial.add(reverse)
                for index, active in enumerate(covered):
                    if not active or (name == "sample-mask" and index):
                        continue
                    if name == "sample-mask-input":
                        bits.add(covered[0])
                    frame[index, y + 1, x + 1] = _pixel(
                        name, positions, x, y, index, covered
                    )
    if name == "sample-mask-input" and bits != {False, True}:
        raise RuntimeError("draw does not distinguish both sample mask values")
    if name in CENTROID and partial != {0, 1}:
        raise RuntimeError("centroid requires partially covered pixels")
    return result


def _pixel(name, positions, x, y, index, covered):
    def plane(sx, sy):
        return ((x + sx) + 2 * (y + sy)) / 4

    if name == "interpolateAtSample":
        return tuple(plane(*position) for position in positions)
    at_sample = name == "sample-interpolation" or (
        name in CENTROID and not all(covered)
    )
    sx, sy = positions[index] if at_sample else (0.5, 0.5)
    if name == "interpolateAtCentroid":
        center = plane(0.5, 0.5)
        centroid = plane(sx, sy)
        return centroid, center, centroid - center, 1
    value = 0
    if name == "sample-index":
        value = index
    elif name == "sample-mask-input":
        value = int(covered[0])
    return (x + sx) / 4, (y + sy) / 4, value, 1
