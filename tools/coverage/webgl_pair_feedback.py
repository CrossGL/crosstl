"""Capture translated WebGL vertex results as interleaved values on GL and ES."""

import ctypes as ct
import struct

from . import webgl

_U, _I, _P = ct.c_uint, ct.c_int, ct.c_void_p
_FLOAT, _VEC4 = 0x1406, 0x8B52
_FRAGMENT = """
precision highp float;
layout(location = 0) out vec4 color;
void main() { color = vec4(1.0); }
"""


def _layout(driver, program, varyings):
    import moderngl

    attributes = [
        name
        for name in program
        if isinstance(program[name], moderngl.Attribute) and program[name].location >= 0
    ]
    if attributes != ["position"]:
        return False
    position = program["position"]
    if (position.gl_type, position.array_length, position.location) != (_VEC4, 1, 0):
        return False
    # No loose uniforms or blocks. Require the exact number and order of
    # interleaved transform feedback fields before allocating the buffer.
    for key, expected in (
        (0x8B86, 0),
        (0x8A36, 0),
        (0x8C83, len(varyings)),
        (0x8C7F, 0x8C8C),
    ):
        actual = _I()
        driver.glGetProgramiv(program.glo, key, ct.byref(actual))
        if actual.value != expected:
            return False
    query = driver._gl(
        "glGetTransformFeedbackVarying", None, _U, _U, _I, _P, _P, _P, _P
    )
    for index, (name, kind) in enumerate(varyings):
        count, field, buf = _I(), _U(), ct.create_string_buffer(64)
        query(program.glo, index, len(buf), None, ct.byref(count), ct.byref(field), buf)
        if (buf.value, field.value, count.value) != (name.encode(), kind, 1):
            return False
    return True


def capture(driver, context, source, feature, own):
    import moderngl

    varyings = [("gl_Position", _VEC4)]
    if feature == "point-size":
        varyings.append(("gl_PointSize", _FLOAT))
    program = own(
        context.program(
            vertex_shader=source,
            fragment_shader=source.splitlines()[0] + _FRAGMENT,
            varyings=[name for name, _ in varyings],
            varyings_capture_mode="interleaved",
        )
    )
    if not _layout(driver, program, varyings):
        return {
            "rebound": (
                "expected position at location 0 and the original vertex feedback layout"
            )
        }
    vertices, instances = len(webgl._POSITIONS), 2
    upload = b"".join(struct.pack("4f", *row) for row in webgl._POSITIONS)
    data = own(context.buffer(upload))
    vao = own(context.vertex_array(program, [(data, "4f", "position")]))
    width = 5 if feature == "point-size" else 4
    words = width * vertices * instances + 4
    output = own(context.buffer(struct.pack("f", -99.0) * words))
    vao.transform(output, mode=moderngl.POINTS, vertices=vertices, instances=instances)
    if data.read() != upload:
        return {"rebound": "vertex inputs changed during capture"}
    raw = output.read()
    if len(raw) != words * 4 or raw[-16:] != struct.pack("4f", *([-99.0] * 4)):
        return {"unrun": "unexpected transform feedback length or guard words"}
    return {"values": list(struct.unpack(f"{words}f", raw))}
