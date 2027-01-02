"""Draw a translated WebGL probe on the EGL worker's actual GL or ES context."""

from __future__ import annotations

import ctypes as ct
import struct
from contextlib import ExitStack

from . import webgl_encoding, webgl_pair_textures, webgl_textures, webgl_uniforms

_I, _U, _P = ct.c_int, ct.c_uint, ct.c_void_p
_FLOAT, _VEC4 = 0x1406, 0x8B52
_FIELDS = {"fin": (_FLOAT, "f"), "iin": (0x1404, "i"), "uin": (0x1405, "I")}
_TYPES = {
    "FLOAT": _FLOAT,
    "FLOAT_VEC2": 0x8B50,
    "FLOAT_VEC3": 0x8B51,
    "FLOAT_VEC4": _VEC4,
    "FLOAT_MAT2": 0x8B5A,
    "FLOAT_MAT3": 0x8B5B,
    "FLOAT_MAT4": 0x8B5C,
    "FLOAT_MAT2x3": 0x8B65,
    "INT": _FIELDS["iin"][0],
    "INT_VEC4": 0x8B55,
    "UNSIGNED_INT": _FIELDS["uin"][0],
    "UNSIGNED_INT_VEC4": 0x8DC8,
    "BOOL": 0x8B56,
    "BOOL_VEC2": 0x8B57,
    "BOOL_VEC4": 0x8B59,
}
_UNIFORM_MATRIX_STRIDE, _UNIFORM_IS_ROW_MAJOR = 0x8A3D, 0x8A3E
_UNIFORM_OFFSET, _UNIFORM_ARRAY_STRIDE, _UNIFORM_BLOCK_INDEX = 0x8A3B, 0x8A3C, 0x8A3A
_ACTIVE_UNIFORMS, _ACTIVE_UNIFORM_BLOCKS = 0x8B86, 0x8A36
_FRAMEBUFFER, _RENDERBUFFER, _COLOR0 = 0x8D40, 0x8D41, 0x8CE0
_SENTINEL = (-8.0, -7.0, -6.0, -5.0)
_VERTEX = """
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""


def _param_field(index, name, kind, offset, count=1, stride=0, matrix=0, row=False):
    return name, (
        _TYPES[kind],
        count,
        index,
        4 * offset,
        4 * stride,
        4 * matrix,
        int(row),
    )


def _block_size(params):
    # Unlike ANGLE's last-field extent the Mesa block includes std140 tail padding.
    return 16 * ((params["size"] + 3) // 4)


def _layout(program, names, params, block_name="Uniforms"):
    if block_name not in program:
        return None
    block = program[block_name]
    if block.binding != 0 or block.size != 512 * len(names):
        return None
    expected = {
        f"{name}[0]": (_FIELDS[name][0], 32, block.index, 512 * i, 16, 0, 0)
        for i, name in enumerate(names)
    }
    if params:
        if "Params" not in program:
            return None
        constants = program["Params"]
        if (
            constants.binding != 0
            or constants.size != _block_size(params)
            or constants.index == block.index
        ):
            return None
        fields = params["fields"]
        if params["registers"]:
            fields = [
                (
                    "crossgl_cbuffer_registers[0]",
                    "UNSIGNED_INT_VEC4",
                    0,
                    params["size"] // 4,
                    4,
                )
            ]
        expected.update(_param_field(constants.index, *field) for field in fields)
    return expected


def _interface(driver, program, names, params, texture, *, es_function=False):
    """Check every active member of both std140 blocks and the single output."""
    gl = driver._gl
    count = _I()
    driver.glGetProgramiv(program.glo, _ACTIVE_UNIFORM_BLOCKS, ct.byref(count))
    if count.value != 1 + bool(params):
        return False
    expected = _layout(program, names, params, "B0" if es_function else "Uniforms")
    driver.glGetProgramiv(program.glo, _ACTIVE_UNIFORMS, ct.byref(count))
    if expected and texture:
        name, sampler = webgl_pair_textures.field(texture)
        expected[name] = sampler
    if not expected or count.value != len(expected):
        return False
    n = len(expected)
    uniform = gl("glGetActiveUniform", None, _U, _U, _I, _P, _P, _P, _P)
    properties = gl("glGetActiveUniformsiv", None, _U, _I, _P, _U, _P)
    columns = []
    for prop in (
        _UNIFORM_BLOCK_INDEX,
        _UNIFORM_OFFSET,
        _UNIFORM_ARRAY_STRIDE,
        _UNIFORM_MATRIX_STRIDE,
        _UNIFORM_IS_ROW_MAJOR,
    ):
        actual = (_I * n)()
        properties(program.glo, n, (_U * n)(*range(n)), prop, actual)
        columns.append(actual)
    for i, layout in enumerate(zip(*columns)):
        name, size, kind = ct.create_string_buffer(64), _I(), _U()
        uniform(program.glo, i, len(name), None, ct.byref(size), ct.byref(kind), name)
        if expected.pop(name.value.decode(), None) != (kind.value, size.value, *layout):
            return False

    return _outputs(gl, program) == [(_VEC4, 1, 0)]


def _outputs(gl, program):
    count = _I()
    # Both desktop GL 4.5 and ES 3.2 support program interface queries.
    output, active_resources = 0x92E4, 0x92F5
    gl("glGetProgramInterfaceiv", None, _U, _U, _U, _P)(
        program.glo, output, active_resources, ct.byref(count)
    )
    props = (_U * 3)(0x92FA, 0x92FB, 0x930E)  # TYPE, ARRAY_SIZE, LOCATION
    read = gl("glGetProgramResourceiv", None, _U, _U, _U, _I, _P, _I, _P, _P)
    outputs = []
    for index in range(count.value):
        actual = (_I * 3)()
        read(program.glo, output, index, 3, props, 3, None, actual)
        outputs.append(tuple(actual))
    return sorted(outputs)


def _uniforms(names, samples, k, feature):
    """Match webgl.mjs uniformRows, including sentinels after each argument."""
    data = bytearray(512 * len(names))
    for i, name in enumerate(names):
        row = samples[name][k] if samples else None
        fmt = "I" if feature in webgl_encoding.WORD_INPUTS else _FIELDS[name][1]
        for j in range(32):
            sample = (k + 1 + j % 15) % 16 if j else k
            value = sample if name == "iin" else (5 * sample % 16) * 0.5 - 3.75
            if row is not None:
                value = row[j] if j < len(row) else 8 + sample
            struct.pack_into(fmt, data, 512 * i + 16 * j, value)
    return data


def _enable(gl, flag, stack):
    if not gl("glIsEnabled", ct.c_ubyte, _U)(flag):
        gl("glEnable", None, _U)(flag)
        stack.callback(gl("glDisable", None, _U), flag)


def _depth_buffer(gl, stack):
    depth = _U()
    gl("glGenRenderbuffers", None, _I, _P)(1, ct.byref(depth))
    stack.callback(gl("glDeleteRenderbuffers", None, _I, _P), 1, ct.byref(depth))
    previous = _I()
    gl("glGetIntegerv", None, _U, _P)(0x8CA7, ct.byref(previous))
    bind = gl("glBindRenderbuffer", None, _U, _U)
    stack.callback(bind, _RENDERBUFFER, previous.value)
    bind(_RENDERBUFFER, depth.value)
    # DEPTH_COMPONENT32F, the same exact attachment and EQUAL test as Chromium.
    gl("glRenderbufferStorage", None, _U, _U, _I, _I)(_RENDERBUFFER, 0x8CAC, 6, 6)
    gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
        _FRAMEBUFFER, 0x8D00, _RENDERBUFFER, depth.value
    )
    gl("glGetIntegerv", None, _U, _P)(0x0B72, ct.byref(previous))
    if not previous.value:
        raise RuntimeError("depth clears require an enabled depth write mask")
    _enable(gl, 0x0B71, stack)
    gl("glGetIntegerv", None, _U, _P)(0x0B74, ct.byref(previous))
    test = gl("glDepthFunc", None, _U)
    stack.callback(test, previous.value)
    test(0x0202)


def _framebuffer(gl, colors, stack, clear=_SENTINEL, *, depth=False):
    # Explicitly select the color attachment for both APIs. Desktop GL's
    # glDrawBuffer and glClearDepth are not available on ES.
    fb = _U()
    gl("glGenFramebuffers", None, _I, _P)(1, ct.byref(fb))
    stack.callback(gl("glDeleteFramebuffers", None, _I, _P), 1, ct.byref(fb))
    gl("glBindFramebuffer", None, _U, _U)(_FRAMEBUFFER, fb.value)
    attachments = [_COLOR0 + i for i in range(len(colors))]
    for attachment, color in zip(attachments, colors):
        gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
            _FRAMEBUFFER, attachment, _RENDERBUFFER, color.glo
        )
    if depth:
        _depth_buffer(gl, stack)
    gl("glDrawBuffers", None, _I, _P)(len(colors), (_U * len(colors))(*attachments))
    gl("glReadBuffer", None, _U)(_COLOR0)
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != 0x8CD5:
        raise RuntimeError("incomplete RGBA32F framebuffer")
    for i in range(len(colors)):
        gl("glClearBufferfv", None, _U, _I, _P)(0x1800, i, (ct.c_float * 4)(*clear))


def _qualifier(version, feature):
    location = "layout(location = 0) " if version == "#version 320 es" else ""
    interpolation = {
        "flat-interpolation": "flat ",
        "centroid-interpolation": "centroid ",
    }.get(feature, "")
    return interpolation + location


def _control(version, feature):
    qualifier = _qualifier(version, feature)
    if feature == "view-index":
        return f"""{version}
#extension GL_OVR_multiview2 : require
precision highp float;
{qualifier}in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{ color = vec4(uv, float(gl_ViewID_OVR), 1.0); }}
"""
    return f"""{version}
precision highp float;
{qualifier}in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{ color = vec4(uv, 0.0, 1.0); }}
"""


def _vertex(version, feature):
    qualifier = _qualifier(version, feature)
    if feature == "view-index":
        version += "\n#extension GL_OVR_multiview2 : require\nlayout(num_views = 2) in;"
    if feature == "point-coordinate":
        return f"""{version}
{qualifier}out vec2 uv;
void main() {{
    uv = vec2(0.75, 0.25);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_PointSize = 4.0;
}}
"""
    # Match the WebGL edge x + y = 3.625 in the four-pixel viewport.
    shrink = "\n    uv *= 0.453125;" if feature == "centroid-interpolation" else ""
    return f"""{version}
{qualifier}out vec2 uv;
void main() {{
    uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));{shrink}
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}}
"""


def _pixels(gl, clear):
    pixels = (ct.c_float * (6 * 6 * 4))()
    gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _P)(
        0, 0, 6, 6, 0x1908, _FLOAT, pixels
    )
    values = []
    for i in range(36):
        rgba = pixels[4 * i : 4 * i + 4]
        if i // 6 < 4 and i % 6 < 4:
            values.extend(rgba)
        elif tuple(rgba) != clear:
            raise RuntimeError("unexpected framebuffer guard pixels")
    return values


def _fragment(driver, context, source, feature, stack, own):
    """Match Chromium's primitive, viewport, attachments and fixed-function tests."""
    import moderngl

    gl = driver._gl
    vertex = _vertex(source.splitlines()[0], feature)
    try:
        program = own(context.program(vertex_shader=vertex, fragment_shader=source))
    except moderngl.Error as error:
        if not str(error).startswith("GLSL Linker failed"):
            raise
        # Prove this context can link the same vertex shader with the
        # expected interface before attributing a rejected link to the target.
        control = _control(source.splitlines()[0], feature)
        own(context.program(vertex_shader=vertex, fragment_shader=control))
        return {"rejected": str(error)}
    count = _I()
    for key in (_ACTIVE_UNIFORM_BLOCKS, _ACTIVE_UNIFORMS):
        driver.glGetProgramiv(program.glo, key, ct.byref(count))
        if count.value:
            return {"rebound": "unexpected uniforms in a fragment with only a UV input"}
    depth = feature == "fragment-depth"
    point = feature == "point-coordinate"
    targets = 2 if feature == "multiple-render-targets" else 1
    outputs = _outputs(gl, program)
    expected = [(_VEC4, 1, location) for location in range(targets)]
    if depth:
        # Both Mesa profiles expose gl_FragDepth as one float without a color location.
        expected.insert(0, (_FLOAT, 1, -1))
    if outputs != expected:
        return {"rebound": f"expected {expected}, found {outputs}"}
    vao = own(context.vertex_array(program, []))
    if feature == "view-index":
        from . import webgl_views

        return webgl_views.draw(driver, context, vertex, vao, stack, own)
    if feature == "centroid-interpolation":
        from . import webgl_centroid

        return webgl_centroid.draw(gl, context, vertex, vao, stack, own)
    # Keep (0, 0) as the origin for gl_FragCoord. Check two extra rows and
    # columns for stray writes in addition to every covered or discarded pixel.
    clear = (-1.0, -2.0, -3.0, -4.0)
    colors = [
        own(context.renderbuffer((6, 6), components=4, dtype="f4"))
        for _ in range(targets)
    ]
    _framebuffer(gl, colors, stack, clear, depth=depth)
    context.viewport = (0, 0, 4, 4)
    stack.callback(setattr, context, "front_face", context.front_face)
    if point:
        desktop = source.startswith("#version 330 core")
        limits = (ct.c_float * 2)()
        gl("glGetFloatv", None, _U, _P)(0x0B12 if desktop else 0x846D, limits)
        if not limits[0] <= 4 <= limits[1]:
            raise RuntimeError("a four-pixel point is unavailable")
        if desktop:
            _enable(gl, 0x8642, stack)  # PROGRAM_POINT_SIZE
    values = []
    draws = {"front-facing": 2, "discard": 2, "fragment-depth": 4}.get(feature, 1)
    for image in range(draws):
        context.front_face = "cw" if feature == "front-facing" and image else "ccw"
        if image:
            if feature == "discard":
                clear = (-5.0, -6.0, -7.0, -8.0)
            gl("glClearBufferfv", None, _U, _I, _P)(0x1800, 0, (ct.c_float * 4)(*clear))
        if depth:
            match = ct.c_float(0.25 + (image + 0.5) / 8)
            gl("glClearBufferfv", None, _U, _I, _P)(0x1801, 0, ct.byref(match))
        if point:
            vao.render(mode=moderngl.POINTS, vertices=1)
        else:
            vao.render(vertices=3)
        for index in range(targets):
            gl("glReadBuffer", None, _U)(_COLOR0 + index)
            values.extend(_pixels(gl, clear))
    return {"values": values}


def _loose_input(driver, program, feature):
    """The unchanged WebGL math source has one loose fin[32] array."""
    from . import webgl_math

    for key, expected in ((_ACTIVE_UNIFORMS, 1), (_ACTIVE_UNIFORM_BLOCKS, 0)):
        count = _I()
        driver.glGetProgramiv(program.glo, key, ct.byref(count))
        if count.value != expected:
            return False
    if "fin" not in program:
        return False
    field = program["fin"]
    # Mesa reports the active prefix up to the last statically accessed
    # index. One or two vec3 inputs consume exactly three or six words.
    words = 6 if feature in webgl_math.BINARY else 3
    return (
        field.location >= 0
        and field.gl_type == _FLOAT
        and field.array_length in (words, 32)
        and _outputs(driver._gl, program) == [(_VEC4, 1, 0)]
    )


def _render(
    driver,
    context,
    source,
    names,
    samples,
    feature,
    *,
    loose=False,
    es_function=False,
    constant=False,
):
    with ExitStack() as stack:

        def own(resource):
            stack.callback(resource.release)
            return resource

        from .webgl_pairs import FRAGMENTS, VERTICES

        if feature in VERTICES:
            from . import webgl_pair_feedback

            color = own(context.renderbuffer((1, 1), components=4, dtype="f4"))
            _framebuffer(driver._gl, [color], stack)
            return webgl_pair_feedback.capture(driver, context, source, feature, own)
        if feature in FRAGMENTS:
            return _fragment(driver, context, source, feature, stack, own)
        program = own(
            context.program(
                vertex_shader=source.splitlines()[0] + _VERTEX, fragment_shader=source
            )
        )
        # Use the translation layout of this WebGL input, including its one
        # row-major array represented by four uvec4 registers.
        params = (
            webgl_uniforms.parameters(feature, "input")
            if feature in webgl_uniforms.NAMES
            else None
        )
        texture = (
            webgl_textures.descriptor(feature)
            if feature in webgl_textures.NAMES
            else None
        )
        if es_function and constant and texture and "u0" not in program:
            # An unused sampler may disappear from the constant-color draw.
            texture = None
        if loose:
            if names != ["fin"] or not _loose_input(driver, program, feature):
                return {"unrun": "unexpected WebGL math uniform or output layout"}
        elif not _interface(
            driver, program, names, params, texture, es_function=es_function
        ):
            return {
                "rebound": (
                    "expected the declared std140 blocks and one vec4 at location 0"
                )
            }
        bind = webgl_pair_textures.bind_es if es_function else webgl_pair_textures.bind
        if texture and not bind(driver, program, stack, texture):
            return {"rebound": "unexpected sampler units"}
        vao = own(context.vertex_array(program, []))
        color = own(context.renderbuffer((18, 3), components=4, dtype="f4"))
        _framebuffer(driver._gl, [color], stack)
        if loose:
            driver._gl("glUseProgram", None, _U)(program.glo)
            upload_floats = driver._gl("glUniform1fv", None, _I, _I, _P)
        else:
            buffer = own(context.buffer(reserve=512 * len(names)))
            buffer.bind_to_uniform_block(0)
        if params:
            # Both uniform blocks default to binding zero. The two validated
            # program-local indices are independent of these binding points.
            program["Params"].binding = 1
            constants = own(context.buffer(reserve=_block_size(params)))
            constants.bind_to_uniform_block(1)
        for k in range(16):
            uniforms = _uniforms(names, samples, k, feature)
            if loose:
                # Upload all 32 elements, including the guard words.
                floats = (ct.c_float * 32)(
                    *(x for x, in struct.iter_unpack("f12x", uniforms))
                )
                upload_floats(program["fin"].location, 32, floats)
            else:
                buffer.write(uniforms)
            if params:
                data = struct.pack(f'{params["size"]}I', *params["rows"][k])
                upload = data.ljust(_block_size(params), b"\xa5")
                constants.write(upload)
            context.viewport = (k + 1, 1, 1, 1)
            vao.render(vertices=3)
        pixels = (ct.c_float * (18 * 3 * 4))()
        driver._gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _P)(
            0, 0, 18, 3, 0x1908, _FLOAT, pixels
        )
        # Each one-pixel viewport lies inside a ring of untouched pixels.
        before, after = 19 * 4, 35 * 4
        if pixels[:before] + pixels[after:] != list(_SENTINEL) * 38:
            return {"unrun": "unexpected framebuffer guard pixels"}
        if params and constants.read() != upload:
            return {"rebound": "uniform block contents changed during the draw"}
        if feature in webgl_encoding.WORD_OUTPUTS:
            # Read the same bits as Chromium's Uint32Array view of the attachment.
            pixels = (ct.c_uint32 * len(pixels)).from_buffer(pixels)
        return {"values": pixels[before:after]}


def _version(es, feature):
    if es:
        return "#version 300 es\n"
    if feature in {
        "packHalf2x16",
        "unpackHalf2x16",
        "packSnorm2x16",
        "unpackSnorm2x16",
    }:
        return "#version 420 core\n"
    if feature in {"packUnorm2x16", "unpackUnorm2x16"}:
        return "#version 400 core\n"
    return "#version 330 core\n"


def profiles(row):
    """The browser must consume the original ESSL 300 shader, with no profile changes on Mesa."""
    return (
        row.into in ("gles", "glsl")
        and len(row.sources) == 2
        and all(isinstance(s, str) for s in row.sources)
        and row.sources[0].startswith("#version 300 es\n")
        and row.sources[1].startswith(_version(row.into == "gles", row.feature.name))
    )


def draw(driver, api, identity, job):
    """Use the isolated EGL worker and its exact compiler profile."""
    from . import linking, webgl_math, webgl_pairs

    if identity != f"{api}-llvmpipe":
        return {"unrun": "no llvmpipe context"}
    source = job["webgl_pair"]
    version = (driver.glGetString(linking._GL_VERSION) or b"").decode()
    es = api == "opengles"
    if not version or version.startswith("OpenGL ES") != es:
        return {"unrun": "unexpected GL context"}
    stage = "vertex" if job["feature"] in webgl_pairs.VERTICES else "fragment"
    es_function = False
    if job.get("native_es"):
        from . import webgl_es_functions, webgl_from_gles

        es_function = job["feature"] in webgl_es_functions.NAMES

        if not (
            es
            and version.startswith("OpenGL ES 3.2 ")
            and (
                job["feature"] in webgl_from_gles.NAMES
                or es_function
                and job.get("names") == ["fin"]
            )
            and source.startswith("#version 320 es\n")
        ):
            return {"unrun": "unexpected native OpenGL ES graphics profile"}
    elif not source.startswith(_version(es, job["feature"])):
        return {"unrun": f"unexpected translated {stage} version"}
    if job["feature"] == "view-index":
        from . import webgl_views

        if reason := webgl_views.unavailable(driver._gl):
            return {"unrun": reason}
    checked = driver.link(linking.SHADER_TYPES[stage], source)
    math_probe = job["feature"] in webgl_math.NAMES
    if not math_probe and checked["status"] != "linked":
        return {"rejected": linking._said(checked), "version": version}
    try:
        import moderngl
    except ImportError:
        return {"unrun": "ModernGL is unavailable"}
    try:
        context = moderngl.get_context()
        info = {"version": version}
        args = job["names"], job["samples"], job["feature"]
        if math_probe:
            # A desktop context must accept this exact ES 300 source. Never
            # replace the version, precision, bindings or expressions.
            native = job.get("original") or ""
            if (
                not native.startswith("#version 300 es\n")
                or "uniform float fin[32];" not in native
            ):
                return {"unrun": "missing original WebGL math source"}
            native_link = driver.link(linking.SHADER_TYPES[stage], native)
            if native_link["status"] != "linked":
                return {"unrun": "original WebGL shader " + linking._said(native_link)}
            reference = _render(driver, context, native, *args, loose=True)
            if (error := context.error) != "GL_NO_ERROR":
                return {"unrun": f"original WebGL draw failed: {error}"}
            if "values" not in reference:
                return {
                    "unrun": reference.get("unrun", "missing original WebGL readback")
                }
            info["original"] = reference["values"]
            if checked["status"] != "linked":
                return {"rejected": linking._said(checked), **info}
        result = _render(
            driver,
            context,
            source,
            *args,
            es_function=es_function,
            constant=job.get("constant", False),
        )
        if (error := context.error) != "GL_NO_ERROR":
            return {"unrun": error}
        return {**result, **info}
    except (OSError, RuntimeError, moderngl.Error) as error:
        return {"unrun": str(error)[:400]}
