"""Deterministic RGBA32F input for OpenGL ES sampler probes."""

from __future__ import annotations

import re
from contextlib import ExitStack

from . import gles_shapes, gles_units

FUNCTIONS = {
    "texelFetch",
    "texelFetchOffset",
    "textureSize",
    "textureGather",
    "textureGatherOffset",
    "textureGatherOffsets",
    "textureGrad",
    "textureGradOffset",
    "textureProjGrad",
    "textureProjGradOffset",
    "textureLod",
    "textureLodOffset",
    "textureProjLod",
    "textureProjLodOffset",
}
_HELPERS = {"texture-in-helper", "texture-argument"}
_ARRAYS = {"array-of-textures", "array-of-textures-loop-index"}
PROBES = FUNCTIONS | _HELPERS | _ARRAYS | {"sampled-texture"} | set(gles_shapes.TYPES)
_GL_SAMPLER_2D = 0x8B5E
_SIZE = (32, 16)
_SHIFT = (65536, 262144)
_UNIFORM = re.compile(r"\buniform (?:highp )?sampler2D (?:u0|tex)(?:\[\d+\])?;")


def remaining(source: str, feature: str) -> str:
    """Leave all unrelated samplers, barriers and uniforms visible to the eligibility check."""
    if feature in gles_shapes.TYPES:
        kind, _ = gles_shapes.TYPES[feature]
        source = source.replace(f"precision highp {kind};", "")
        return source.replace(f"uniform {kind} tex;", "", 1)
    source = source.replace("precision highp sampler2D;", "")
    if feature == "texture-argument":
        source = source.replace("lookup(sampler2D ", "lookup(")
    return _UNIFORM.sub("", source, count=1)


def inputs(feature: str, names):
    """Keep fetch coordinates and LOD legal together. Never project through zero."""
    import numpy as np

    from . import execution

    integer = feature in ("textureSize", "texelFetch", "texelFetchOffset")
    expected = "iin" if integer else "fin"
    if tuple(names) != (expected,):
        raise ValueError("unexpected sampler input buffer")
    if feature in gles_shapes.TYPES:
        return gles_shapes.inputs(feature, execution.THREADS + execution.SPAN)
    if integer:
        # Each input element can serve as a coordinate and a mip index. Even
        # level two is 8 by 4, so all three values are valid in every role.
        return execution.inputs("iin") % 3
    # Exactly representable coordinates on either side of the LOD midpoint.
    values = np.array([3, 30, 47, 58, 83, 93, 69, 13, 66, 53, 31, 100], np.float32)
    return np.resize(values / 128, execution.THREADS + execution.SPAN)


def units(driver, shader, feature: str, output: bool):
    """Require the linked sampler's type, name and units, including both array elements."""
    name = "u0" if feature in FUNCTIONS else "tex"
    # The native probe and the round trip declare explicit texture units.
    # The independent CrossGL output probe allocates its first texture at zero.
    start = 0 if output else (8 if feature in FUNCTIONS else 3)
    expected = [start, start + 1] if feature in _ARRAYS else [start]
    kind = (
        gles_shapes.TYPES[feature][1]
        if feature in gles_shapes.TYPES
        else _GL_SAMPLER_2D
    )
    if not gles_units.bound(driver, shader, start, name, len(expected), kind):
        return None
    return expected


def _bind(context, stack, slot, index, shifted):
    """Supply distinct, exactly representable texels, levels, channels and array elements."""
    import moderngl
    import numpy as np

    def data(level):
        width, height = (max(1, d >> level) for d in _SIZE)
        words = 1 + np.arange(width * height * 4, dtype=np.float32)
        base = level * 4096 + index * 32768 + (_SHIFT[index] if shifted else 0)
        return (np.float32(base) + words * (index + 1)).tobytes()

    texture = context.texture(_SIZE, 4, data(0), dtype="f4")
    stack.callback(texture.release)
    texture.build_mipmaps(0, 5)
    for level in range(1, 6):
        texture.write(data(level), level=level)
    texture.filter = moderngl.NEAREST_MIPMAP_NEAREST, moderngl.NEAREST
    texture.use(slot)


def readbacks(context, driver, feature, slots, dispatch):
    """Use two texture payloads except when only the mip dimensions are queried."""
    results = []
    for shifted in ((False,) if feature == "textureSize" else (False, True)):
        with ExitStack() as stack:
            for index, slot in enumerate(slots):
                if feature in gles_shapes.TYPES:
                    gles_shapes.bind(
                        context,
                        driver,
                        stack,
                        feature,
                        slot,
                        _SHIFT[index] if shifted else 0,
                    )
                else:
                    _bind(context, stack, slot, index, shifted)
            results.append(dispatch())
    return results


def valid_reference(feature, raw, references, count):
    """Require each result component to track the known change to the input texture."""
    import numpy as np

    if feature == "textureSize":
        levels = np.frombuffer(raw, dtype=np.int32, count=count // 2)
        expected = np.array(_SIZE) >> levels[:, None]
        sizes = np.frombuffer(references[0][0], dtype=np.int32, count=count)
        return np.array_equal(sizes, expected.ravel())
    first, second = (
        np.frombuffer(raw, dtype=np.float32, count=count) for raw, _ in references
    )
    if feature in gles_shapes.TYPES:
        values = np.frombuffer(raw, dtype=np.float32, count=count)
        if not np.array_equal(first, gles_shapes.expected(feature, values)):
            return False
    delta = sum(_SHIFT) if feature in _ARRAYS else _SHIFT[0]
    if feature in _HELPERS:
        delta *= 2
    width = 4 if feature in FUNCTIONS else 1
    return (
        np.isfinite(first).all()
        and np.ptp(first[::width]) > 0
        and np.all(second - first == delta)
    )
