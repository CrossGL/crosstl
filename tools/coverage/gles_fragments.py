"""Read deterministic GLSL ES fragment rows on the linker's actual ES context."""

import ctypes
import re
from contextlib import ExitStack

from . import (
    gles_draw,
    gles_fragment_textures,
    gles_qualifiers,
    gles_samples,
    gles_views,
)
from .model import Param, Signature, Type

_U, _I, _F = ctypes.c_uint, ctypes.c_int, ctypes.c_float
_PTR = ctypes.c_void_p
_COLOR = 0x1800
_RGBA, _FLOAT = 0x1908, 0x1406
_SIDE = gles_draw.SIDE
_CLEAR = (-8.0, -7.0, -6.0, -5.0)


_POINTS, _TRIANGLES = 0, 4


def _qualifier(fragment):
    return "" if "CROSSGL_LOCATION(0)" in fragment else "layout(location = 0) "


def _vertex(fragment, name):
    """Match the actual ES varying. CROSSGL_LOCATION is empty outside SPIR-V builds."""
    version = fragment.splitlines()[0]
    qualifier = _qualifier(fragment)
    if name == "view-index":
        version += "\n#extension GL_OVR_multiview2 : require\nlayout(num_views = 2) in;"
    if name == "flat-interpolation":
        qualifier += "flat "
    for method in ("sample", "centroid"):
        if name == f"{method}-interpolation" and f"{method} in vec2 uv;" in fragment:
            qualifier += f"{method} "
    kind = "vec2"
    if name == "noperspective-interpolation":
        # Match the actual qualifier so dropping it produces an observable
        # perspective-correct value, rather than a mismatched stage interface.
        if "noperspective in vec2 uv;" in fragment:
            version += "\n#extension GL_NV_shader_noperspective_interpolation : require"
            qualifier += "noperspective "
        # Two unclipped triangles keep exact viewport coordinates even with
        # unequal w. Clipping a larger triangle would round the varying.
        body = """    int i = gl_VertexID % 3;
    vec2 p = vec2(float((i << 1) & 2), float(i & 2)) * 0.5;
    if (gl_VertexID >= 3) p = vec2(1.0) - p;
    uv = reverse ? p.yx : p;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0) * float(1 << i);"""
    elif name in INTERPOLANTS or name in gles_samples.PARTIAL:
        # The partial triangle spans 3.625 pixels of our four-pixel viewport.
        partial = name in gles_samples.PARTIAL
        scalar = name in INTERPOLANTS
        kind = "float" if scalar else "vec2"
        body = f"""    int i = gl_VertexID;
    vec2 p = vec2(float((i << 1) & 2), float(i & 2)){' * 0.453125' if partial else ''};
    vec2 q = reverse ? {'vec2(1.0) - p' if partial else 'p.yx'} : p;
    uv = {'q.x + 2.0 * q.y' if scalar else 'q'};
    gl_Position = vec4(q * 2.0 - 1.0, 0.0, 1.0);"""
    elif name == "early-fragment-tests":
        body = """    int i = gl_VertexID;
    vec2 p = vec2(float((i << 1) & 2), float(i & 2));
    uv = reverse ? vec2(1.0) - p : p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);"""
    elif name == "helper-invocation":
        # One column of the 2x2 quad at (2, 2) is covered, then one row.
        # Helper values form a plane in the quad, changing along just one axis.
        body = """    uv = reverse ? vec2(0.75, 0.5) : vec2(0.25, 0.5);
    vec2 p = vec2(-0.375, -0.5);
    if (gl_VertexID == 1) p.x += 0.375;
    if (gl_VertexID == 2) p.y += 1.5;
    gl_Position = vec4(reverse ? p.yx : p, 0.0, 1.0);"""
    elif name == "point-coordinate":
        body = """    uv = reverse ? vec2(0.75, 0.5) : vec2(0.25, 0.5);
    gl_PointSize = reverse ? 2.0 : 4.0;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);"""
    else:
        # Swap the axes to reverse both the triangle winding and the provoking UV.
        body = """    int i = gl_VertexID % 3;
    vec2 p = vec2(float((i << 1) & 2), float(i & 2));
    uv = reverse ? p.yx : p;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);"""
        if name == "conservative-depth":
            # Input depth must not exceed any value promised by depth_greater.
            body += "\n    gl_Position.z = -1.0;"
        if name == "primitive-id":
            # Precede the second draw's visible triangle with an offscreen primitive.
            body += "\n    if (reverse && gl_VertexID < 3) gl_Position.x += 8.0;"
    return f"""{version}
precision highp float;
uniform bool reverse;
{qualifier}out {kind} uv;
void main() {{
{body}
}}
"""


def _program(driver, stack, fragment, name):
    vertex = _vertex(fragment, name)
    geometry = None
    if name in ("layer", "viewport-index"):
        geometry = gles_views.geometry(name, _qualifier(fragment))
    program = gles_draw.program(driver, stack, vertex, fragment, geometry=geometry)
    loc = driver._gl("glGetUniformLocation", _I, _U, ctypes.c_char_p)(
        program, b"reverse"
    )
    if loc < 0:
        raise RuntimeError("missing reverse orientation uniform")
    output = driver._gl("glGetFragDataLocation", _I, _U, ctypes.c_char_p)
    for slot, output_name in _OUTPUT.findall(fragment):
        if output(program, output_name.encode()) != int(slot):
            raise RuntimeError(
                f"fragment output {output_name} inactive at location {slot}"
            )
    return program, loc


_DEPTH = ("fragment-depth", "conservative-depth")


def _frames(name):
    return 4 if name in _DEPTH else 2


def _count(name):
    if name in gles_views.LAYERED:
        return gles_views.LAYERS
    return 2 if name == "multiple-render-targets" else 1


def _read(driver, fragment, name, output=False):
    import numpy as np

    gl = driver._gl
    count = _count(name)
    result = np.full((_frames(name), count, _SIDE, _SIDE, 4), np.nan, dtype=np.float32)
    with ExitStack() as stack:
        if name in gles_views.PROBES:
            gles_views.prepare(driver, stack, name)
        gles_draw.prepare(driver, stack)
        if name == "viewport-index":
            gles_views.narrow_second(gl)
        program, loc = _program(driver, stack, fragment, name)
        sampled = name in gles_fragment_textures.SIGNATURES
        if sampled:
            gles_fragment_textures.bind(driver, stack, program, output)
        texture = None
        if name in gles_views.LAYERED:
            texture, locations = gles_views.targets(driver, stack)
        else:
            locations = gles_draw.targets(driver, stack, count)
        early = name == "early-fragment-tests"
        if name == "conservative-depth":
            depth_range = (_F * 2)()
            gl("glGetFloatv", None, _U, _PTR)(0x0B70, depth_range)
            if tuple(depth_range) != (0.0, 1.0):
                raise RuntimeError("depth_greater requires the default depth range")
        if name in _DEPTH or early:
            gles_draw.depth_columns(driver, stack, writable=early)
        draw = gl("glDrawArrays", None, _U, _I, _I)
        for draw_index, frame in enumerate(result):
            reverse = draw_index % 2
            if sampled:
                gles_fragment_textures.upload(driver, draw_index)
            for index in range(count):
                if texture is not None:
                    gles_views.select(gl, texture, index)
                gl("glClearBufferfv", None, _U, _I, _PTR)(
                    _COLOR, 0 if texture is not None else index, (_F * 4)(*_CLEAR)
                )
            if texture is not None:
                gles_views.attach(gl, texture, name)
            gl("glUniform1i", None, _I, _I)(loc, reverse)
            if early:
                # GL_ALWAYS writes 0.5 even where discard suppresses color.
                # The mirrored GL_EQUAL pass must find those depth writes.
                gl("glDepthFunc", None, _U)(0x0202 if reverse else 0x0207)
            if name in _DEPTH:
                # Every pixel must pass GL_EQUAL and fail GL_NOTEQUAL.
                gl("glDepthFunc", None, _U)(0x0202 if draw_index < 2 else 0x0205)
            if name == "point-coordinate":
                draw(_POINTS, 0, 1)
            else:
                two = name == "noperspective-interpolation" or (
                    reverse and name == "primitive-id"
                )
                draw(_TRIANGLES, 0, 6 if two else 3)
            for index, (location, image) in enumerate(zip(locations, frame)):
                if texture is not None:
                    gles_views.select(gl, texture, index)
                gl("glReadBuffer", None, _U)(location)
                gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)(
                    0, 0, _SIDE, _SIDE, _RGBA, _FLOAT, image.ctypes.data
                )
            if error := gl("glGetError", _U)():
                raise RuntimeError(hex(error))
    if error := gl("glGetError", _U)():
        raise RuntimeError(f"fragment cleanup failed with GL error {error:#x}")
    return result


def _expected(name, positions=None):
    """A 4x4 viewport starts at (1, 1). Pixels outside it and discarded samples stay untouched."""

    import numpy as np

    if name in gles_samples.PROBES:
        return gles_samples.expected(name, positions, _CLEAR)
    y, x = np.mgrid[:4, :4].astype(np.float32) + 0.5
    u, v = x / 4, y / 4
    count = _count(name)
    result = np.full((_frames(name), count, _SIDE, _SIDE, 4), _CLEAR, np.float32)
    # Both depth comparisons with GL_NOTEQUAL leave the clear colour untouched.
    for reverse, frame in enumerate(result[:2]):
        if name in gles_views.PROBES:
            gles_views.expected(frame, name, reverse, u, v)
            continue
        if name == "helper-invocation":
            if reverse:
                frame[0, 2, 2:4] = (0.75, 0.5, 0, 2)
            else:
                frame[0, 2:4, 2] = (0.25, 0.5, 0, 1)
            continue
        pixels = frame[0, 1:-1, 1:-1]
        pixels[..., 0] = u
        pixels[..., 1] = v
        pixels[..., 2:] = (0, 1)
        if name in gles_fragment_textures.SIGNATURES:
            pixels[:] = gles_fragment_textures.expected(name, reverse)
        if name == "interpolateAtOffset":
            # The varying changes by 1/4 horizontally and 1/2 vertically.
            scalar = u + 2 * v
            pixels[..., 0] = scalar - 1 / 16
            pixels[..., 1] = scalar + 5 / 32
            pixels[..., 2] = scalar
        if name in DERIVATIVES:
            pixels[..., :3] = DERIVATIVES[name]
            pixels[..., 3] = u * 0.5 + v
        if name in ("discard", "early-fragment-tests"):
            if name == "early-fragment-tests" and reverse:
                pixels[..., :2] = 1.0 - pixels[..., :2]
            pixels[pixels[..., 0] < 0.5] = _CLEAR
        if name == "primitive-id":
            pixels[..., 2] = reverse
        if name == "point-coordinate":
            # Point coordinates start at the top left. The second footprint
            # covers the central two rows and columns only.
            if reverse:
                pixels[:] = _CLEAR
                center = pixels[1:-1, 1:-1]
                center[..., 0] = (0.25, 0.75)
                center[..., 1] = ((0.75,), (0.25,))
                center[..., 2:] = (0.75, 1)
            else:
                pixels[..., 1] = 1.0 - v
                pixels[..., 2] = 0.25
        if name == "fragment-coordinate":
            pixels[..., 0] += (x + 1) * 0.5
            pixels[..., 1] += (y + 1) * 0.5
            pixels[..., 2] = 0.5
        if name == "flat-interpolation":
            pixels[..., :2] = (2, 0) if reverse else (0, 2)
        if name == "multiple-render-targets" or (name == "front-facing" and reverse):
            colors = frame[-1, 1:-1, 1:-1]
            colors[..., 0] = v
            colors[..., 1] = u
            colors[..., 2:] = (1, 1)
    return result


# The three input planes change by these exact amounts per pixel in the 4x4 viewport.
_DX, _DY = (1.0, -2.0, 0.5), (-0.5, 1.0, 3.5)
DERIVATIVES = {
    "dFdx": _DX,
    "dFdy": _DY,
    "fwidth": tuple(abs(x) + abs(y) for x, y in zip(_DX, _DY)),
}
_VEC3 = Type("float", (3,))


_SCALAR = Type("float")
INTERPOLANTS = {
    "interpolateAtOffset": Signature(
        _SCALAR, (Param(_SCALAR), Param(Type("float", (2,))))
    ),
    "interpolateAtSample": Signature(_SCALAR, (Param(_SCALAR), Param(Type("int")))),
    "interpolateAtCentroid": Signature(_SCALAR, (Param(_SCALAR),)),
}


def _overload(feature, signature):
    return (
        feature.language == "gles"
        and feature.name == feature.crossgl
        and feature.stage == "fragment"
        and feature.category == "function"
        and feature.signature == signature
        and not (
            feature.spelling
            or feature.target
            or feature.counterpart
            or feature.extension
        )
    )


def interpolant(feature):
    return feature.name in INTERPOLANTS and _overload(
        feature, INTERPOLANTS[feature.name]
    )


def interpolation_source(name, dialect):
    """Read a scalar plane without writing one SSBO word from every fragment."""
    uv = dialect.stage_input("uv")
    if name == "interpolateAtSample":
        lines = [f"float s{i} = interpolateAtSample({uv}, {i});" for i in range(4)]
        color = "vec4(s0, s1, s2, s3)"
    elif name == "interpolateAtCentroid":
        lines = [f"float center = interpolateAtCentroid({uv});"]
        color = f"vec4(center, {uv}, center - {uv}, 1.0)"
    else:
        lines = [
            f"float first = interpolateAtOffset({uv}, vec2(0.25, -0.25));",
            f"float second = interpolateAtOffset({uv}, vec2(-0.125, 0.375));",
        ]
        color = f"vec4(first, second, {uv}, 1.0)"
    return dialect.fragment([], lines, inputs=[("float", "uv")], fragment_color=color)


def derivative(feature):
    return feature.name in DERIVATIVES and _overload(
        feature, Signature(_VEC3, (Param(_VEC3),))
    )


def derivative_source(name, dialect):
    """Use smooth pixel gradients in every lane and a separate output per fragment."""
    uv = dialect.stage_input("uv")
    return dialect.fragment(
        [],
        [
            f"vec3 a0 = vec3(4.0, -8.0, 2.0) * {uv}.x + vec3(-2.0, 4.0, 14.0) * {uv}.y;",
            f"vec3 r = {name}(a0);",
        ],
        inputs=[("vec2", "uv")],
        fragment_color=f"vec4(r, {uv}.x * 0.5 + {uv}.y)",
    )


NATIVE_MISMATCH = "native fragment pixels differ from the expected framebuffer"
_PIPELINE = ("helper-invocation", "early-fragment-tests")
PROBES = {
    **gles_views.PROBES,
    **gles_samples.PROBES,
    **dict.fromkeys(DERIVATIVES, "function"),
    **dict.fromkeys(gles_fragment_textures.SIGNATURES, "function"),
    "fragment": "stage",
    "discard": "control-flow",
    "fragment-coordinate": "graphics",
    "point-coordinate": "graphics",
    **dict.fromkeys(_PIPELINE, "graphics"),
    "primitive-id": "graphics",
    **dict.fromkeys(_DEPTH, "graphics"),
    "front-facing": "graphics",
    "flat-interpolation": "graphics",
    "noperspective-interpolation": "graphics",
    "interpolateAtOffset": "function",
    "multiple-render-targets": "graphics",
}
_OUTPUT = re.compile(r"layout\(location = (\d+)\) out vec4 (\w+);")
_INPUT = re.compile(
    r"(?:layout\(location = 0\)|CROSSGL_LOCATION\(0\)) (flat |noperspective |sample |centroid )?in (vec2|float) uv;"
)
_EXTRA = re.compile(
    r"\b(?:uniform|buffer|inout|shared|atomic\w*|sampler\w*|image\w*|for|while|do)\b"
)


def _shape(text, name, output=False):
    versions = {"#version 300 es", "#version 320 es"}
    if name in _PIPELINE:
        versions = (
            {"#version 310 es", "#version 320 es"} if output else {"#version 320 es"}
        )
        if name == "early-fragment-tests":
            # Keep a lost execution mode runnable so the second draw exposes it.
            text = text.replace("layout(early_fragment_tests) in;", "", 1)
    if name in gles_views.PROBES and not (name == "view-index" and output):
        versions = {"#version 320 es"}
    if name in gles_fragment_textures.SIGNATURES:
        versions = {"#version 310 es"} if output else {"#version 320 es"}
        text = gles_fragment_textures.remaining(text, output)
        if not text:
            return False
    if name in gles_samples.PROBES:
        versions = (
            {"#version 300 es"}
            if name == "centroid-interpolation" and output
            else {"#version 320 es"}
        )
    if name == "interpolateAtSample" and "interpolateAtSample" in re.sub(
        r"interpolateAtSample\(uv, [0-3]\)", "", text
    ):
        return False
    if name != "sample-mask" and re.search(r"\bgl_SampleMask\b", text):
        return False
    if name == "conservative-depth":
        # Keep a dropped qualifier visible to the independent compiler check.
        # Any other depth declaration would need different raster conditions.
        text = text.replace("layout(depth_greater) out float gl_FragDepth;", "", 1)
        # Both UV axes are in [0, 1]. Only run known nonnegative depth
        # expressions, even for a broken shader that promises depth_greater.
        expression = re.sub(r"[\s()]", "", text)
        expression = re.sub(
            r"gl_FragDepth=(?:uv\.[xy]\*0\.5\+0\.25|[01]\.0);", "", expression, count=1
        )
        if "gl_FragDepth" in expression:
            return False
    if name not in _DEPTH and "gl_FragDepth" in text:
        return False
    inputs = _INPUT.findall(text)
    kind = "float" if name in INTERPOLANTS else "vec2"
    allowed = {"flat "} if name == "flat-interpolation" else {""}
    if name == "noperspective-interpolation":
        allowed.add("noperspective ")
    if name == "sample-interpolation":
        allowed.add("sample ")
    if name == "centroid-interpolation":
        allowed.add("centroid ")
    if (
        _EXTRA.search(text)
        or len(inputs) != 1
        or inputs[0][0] not in allowed
        or inputs[0][1] != kind
    ):
        return False
    if len(re.findall(r"\bin\b", text)) != 1:
        return False
    count = 2 if name == "multiple-render-targets" else 1
    return (
        text.splitlines()[0] in versions
        and len(re.findall(r"\bout\b", text)) == count
        and sorted(int(number) for number, _ in _OUTPUT.findall(text))
        == list(range(count))
    )


def pipeline(feature):
    return (
        feature.language == "gles"
        and feature.name in _PIPELINE
        and feature.category == "graphics"
        and feature.stage == "fragment"
        and _known(feature)
    )


def _known(feature):
    if feature.name in INTERPOLANTS:
        return interpolant(feature)
    if (
        feature.name in gles_views.PROBES
        or feature.name in gles_samples.PROBES
        or feature.name in ("noperspective-interpolation", "conservative-depth")
        or feature.name in _PIPELINE
    ) and (feature.spelling or feature.crossgl):
        return False
    if feature.name in DERIVATIVES:
        return derivative(feature)
    if feature.name in gles_fragment_textures.SIGNATURES:
        return gles_fragment_textures.accepts(feature)
    return not (
        feature.signature or feature.counterpart or feature.target or feature.extension
    )


def accepts(result):
    f = result.feature
    return (
        not result.into
        and result.direction in ("input", "output")
        and f.language == "gles"
        and f.stage == "fragment"
        and PROBES.get(f.name) == f.category
        and _known(f)
        and _shape(result.sources[0], f.name)
    )


def compare(sources, name, driver, *, output=False):
    """Require exact native and translated pixels in every draw, including each border."""
    from . import execution

    try:
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    if driver is None:
        return {"unrun": "missing ES fragment context"}
    if (
        len(sources) != 2
        or name not in PROBES
        or not _shape(sources[0], name)
        or not _shape(sources[1], name, output)
    ):
        return {"unrun": "the translation needs a different fragment interface"}
    role = "its native probe"
    try:
        with ExitStack() as stack:
            samples = (
                gles_samples.Target(driver, stack, name)
                if name in gles_samples.PROBES
                else None
            )
            target = _expected(name, samples.positions if samples else None)
            bits = target.view(np.uint32)

            def read(text, generated=False):
                if samples is None:
                    return _read(driver, text, name, generated)
                return samples.read(*_program(driver, stack, text, name), _CLEAR)

            native = read(sources[0])
            if not np.array_equal(native.view(np.uint32), bits):
                return {"unrun": NATIVE_MISMATCH}
            if issue := gles_qualifiers.check(sources[0], name, native=True):
                return issue
            role = "the translation"
            actual = read(sources[1], output)
            if issue := gles_qualifiers.check(sources[1], name, native=False):
                return issue
    except (RuntimeError, ValueError) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
    if np.array_equal(actual.view(np.uint32), bits):
        return {"matched": True}
    draw, slot, y, x, c = np.argwhere(actual.view(np.uint32) != bits)[0]
    index = (draw, slot, y, x, c)
    location = "sample" if samples else "attachment"
    return {
        "wrong": (
            f"{execution.DIVERGED}\nDraw {draw}, {location} {slot}, pixel ({x}, {y}), channel {c} is {actual[index]}, expected {target[index]}."
        )
    }
