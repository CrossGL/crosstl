"""Controlled 2D mip levels, texture layers and cube faces for WebGL 2."""

from functools import lru_cache

from .model import Param, Signature, Type

_RESOURCES = {
    "sampled-texture": "2D",
    "texture-in-helper": "2D",
    "texture-argument": "2D",
    "array-of-textures": "2D",
    "texture-3d": "3D",
    "texture-cube": "CUBE",
    "texture-2d-array": "2D_ARRAY",
}


def _functions():
    two = Type("float", (2,))
    tex = Param(Type.other("sampler2D"))
    color = Type("float", (4,))
    integer = Param(Type("int"))
    coords = Type("int", (2,))
    yield "textureSize", Signature(coords, (tex, integer))
    for offset in (False, True):
        suffix = "Offset" if offset else ""
        last = (Param(coords, "const"),) if offset else ()
        yield "texelFetch" + suffix, Signature(
            color, (tex, Param(coords), integer, *last)
        )
        for name, kind in (("texture", two), ("textureProj", Type("float", (3,)))):
            for op, args in (
                ("", ()),
                ("Lod", (Param(Type("float")),)),
                ("Grad", (Param(two), Param(two))),
            ):
                yield name + op + suffix, Signature(
                    color, (tex, Param(kind), *args, *last)
                )


_FUNCTIONS = dict(_functions())
NAMES = frozenset(_FUNCTIONS.keys() | _RESOURCES.keys())


def named(category, name):
    return (
        category == "resource"
        and name in _RESOURCES
        or category == "function"
        and name in _FUNCTIONS
    )


def exact_function(feature):
    return (
        feature.category == "function"
        and feature.name in _FUNCTIONS
        and not feature.counterpart
        and feature.signature == _FUNCTIONS[feature.name]
    )


def projection(feature):
    if (
        feature.name in _RESOURCES
        and feature.stage == "compute"
        and feature.category == "resource"
        and feature.signature is None
        and not feature.counterpart
    ):
        return "vec4(outp[0], 1.0, 2.0, 3.0)"
    if feature.stage != "fragment" or not exact_function(feature):
        return ""
    if feature.name == "textureSize":
        return "vec4(vec2(outp[0]), 2.0, 3.0)"
    return "outp[0]"


def input_name(name):
    return "iin" if name.startswith("texelFetch") or name == "textureSize" else "fin"


def descriptor(name):
    kind = _RESOURCES.get(name, "2D")
    return {
        "kind": kind,
        "count": 2 if name == "array-of-textures" else 1,
        "sampler": "tex" if name in _RESOURCES else "u0",
        "width": 5 if kind == "CUBE" else 8,
        "height": 5 if name in _RESOURCES else 4,
        "levels": 1 if name in _RESOURCES else 4,
    }


def _texel(x, y, *, level=0, layer=0, unit=0):
    # Every channel is a multiple of 1/256 in the lowp range, even in a
    # shader without an explicit sampler precision.
    value = (1 + x + 8 * y + 40 * layer + 64 * (level + unit)) / 256
    return value, 2 * value - 1.875, 1 + value, 1 - value


def _resource(name, k):
    x = k % 8
    u = (x + 0.5) / 8
    layer = 1 if name in {"texture-2d-array", "texture-3d"} else 0
    y = 2
    if name == "texture-cube":
        # (u, .5, 1) selects positive Z or either X face. Keep all
        # components away from edges and major-axis ties.
        u = (-3, -2, -1.25, -0.75, -0.375, 0, 0.375, 0.75, 1.25, 2, 3)[k % 11]
        if abs(u) > 1:
            layer = 0 if u > 0 else 1
            x = int(2.5 * (1 - 1 / u))
            y = int(2.5 * (1 - 0.5 / abs(u)))
        else:
            layer = 4
            x = int(2.5 * (1 + u))
            y = 1
    value = _texel(x, y, layer=layer)[0]
    if name == "array-of-textures":
        value += _texel(x, y, unit=1)[1]
    if name in {"texture-in-helper", "texture-argument"}:
        value *= 2
    return (u,), (value, 1, 2, 3)


def _sample(name, k, shifted):
    offset = name.endswith("Offset")
    if name == "textureSize":
        level = k % 4
        return (level,), (8 >> level, max(1, 4 >> level), 2, 3)
    # Offset rows use (+1,-1) in both shaders. Ensure the source and
    # destination texels are in range, including at the smaller mip.
    explicit = name.startswith("texelFetch") or "Lod" in name or "Grad" in name
    level = k % (2 if offset else 4) if explicit else 0
    width, height = 8 >> level, max(1, 4 >> level)
    x = (k * 3 + k // 4) % (width - offset)
    y = (k + k // 3) % (height - offset) + offset
    if name.startswith("texelFetch"):
        args = (x, y, level)
    else:
        u, v = (x + 0.5) / width, (y + 0.5) / height
        args = (2 * u, 2 * v, 2) if "Proj" in name else (u, v)
        if "Lod" in name:
            args += (level,)
        if "Grad" in name:
            # Alternate the dominant derivative so dropping either gradient
            # independently changes the selected mip.
            dx, dy = (1 << level) / 8, (1 << level) / 4
            args += (dx, 0, 0, dy / 4) if k // 4 % 2 else (dx / 4, 0, 0, dy)
    # Use the same coordinates for both draws. Only the fetch offset changes.
    delta = offset and shifted
    return args, _texel(x + delta, y - delta, level=level)


@lru_cache(maxsize=2 * len(NAMES))
def cases(name, *, shifted=True):
    rows = [
        _resource(name, k) if name in _RESOURCES else _sample(name, k, shifted)
        for k in range(16)
    ]
    return {input_name(name): [samples for samples, _ in rows]}, [
        v for _, pixel in rows for v in pixel
    ]
