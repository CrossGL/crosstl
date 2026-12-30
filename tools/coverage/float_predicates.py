"""Verify floating-point classification and comparison masks in compute probes."""

from __future__ import annotations

import operator

from .model import Param, Signature, Type

# Each row of the mask buffer holds one component across all invocations.
_GLSL = {"isinf": "inf", "isnan": "nan"}
_VECTOR = {
    "glsl": (3, _GLSL),
    "gles": (3, _GLSL),
    "spirv": (3, {"OpIsInf": "inf", "OpIsNan": "nan"}),
    "hlsl": (
        2,
        {"isfinite": "finite", "isinf": "inf", "isnan": "nan", "isnormal": "normal"},
    ),
    "slang": (2, {"isfinite": "finite", "isinf": "inf", "isnan": "nan"}),
    "rust": (3, {"Vec3::is_finite_mask": "finite", "Vec3::is_nan_mask": "nan"}),
}

_RUST_INPUTS = {
    "Float": (Type("float"), 1),
    "Vec3": (Type("float", (3,)), 3),
    "Quat": (Type.other("Quat"), 4),
    "Mat4": (Type("float", (4, 4)), 16),
}
_RUST_METHODS = {
    "is_nan": "nan",
    "is_finite": "finite",
    "is_infinite": "inf",
    "is_normal": "normal",
    "is_subnormal": "subnormal",
}

_RELATIONS = {
    "equal": operator.eq,
    "notEqual": operator.ne,
    "lessThan": operator.lt,
    "lessThanEqual": operator.le,
    "greaterThan": operator.gt,
    "greaterThanEqual": operator.ge,
}
_RUST_RELATIONS = {
    "Vec3::cmpeq": "equal",
    "Vec3::cmpne": "notEqual",
    "Vec3::cmplt": "lessThan",
    "Vec3::cmple": "lessThanEqual",
    "Vec3::cmpgt": "greaterThan",
    "Vec3::cmpge": "greaterThanEqual",
}
_RELATION_SIGNATURE = Signature(Type("bool", (3,)), (Param(Type("float", (3,))),) * 2)
GLES = frozenset(_GLSL) | frozenset(_RELATIONS)


def _relation(feature):
    """Only comparisons of two adjacent float triples returning one mask."""
    if (
        feature.language in ("glsl", "gles")
        and feature.group == "vector-relational-functions"
    ):
        name = feature.name
    elif feature.language == "rust" and feature.group == "vec3":
        name = _RUST_RELATIONS.get(feature.name)
    else:
        return None
    if (
        name in _RELATIONS
        and feature.signature == _RELATION_SIGNATURE
        and not (feature.counterpart or feature.target or feature.extension)
    ):
        return name
    return None


def _components(values, width, threads):
    import numpy as np

    return np.concatenate([values[i : i + threads] for i in range(width)])


def _compare(name, values, threads):
    import numpy as np

    # Invocation i compares fin[i:i+3] to fin[i+3:i+6]. Keep the random
    # tail, but give X, Y and Z ties of both signed zeros and equal nonzero
    # numbers as well as an adjacent pair one binary32 step apart.
    prefix = (-2, 1, -0.0, 1, -2, 0.0, 1 + 2**-23, -2, -1)
    if len(values) < max(len(prefix), threads + 5):
        return None
    values[: len(prefix)] = prefix
    flags = _RELATIONS[name](values[:-3], values[3:])
    return _components(flags, 3, threads).astype(np.uint32)


def _rust_operation(feature):
    receiver, _, method = feature.name.partition("::")
    if receiver not in _RUST_INPUTS or method not in _RUST_METHODS:
        return None
    if receiver != "Float" and method not in ("is_nan", "is_finite"):
        return None
    argument, span = _RUST_INPUTS[receiver]
    if feature.signature != Signature(Type("bool"), (Param(argument),)):
        return None
    return _RUST_METHODS[method], span


def _operation(feature, *, building=False):
    language = feature.language
    if language == "gles" and (
        feature.group != "common-functions"
        or feature.counterpart
        or feature.target
        or feature.extension
    ):
        return None
    # Native SPIR-V instructions use a GLSL probe before disassembly.
    if (
        building
        and language == "glsl"
        and feature.group == "core-relational-and-logical"
    ):
        language = "spirv"
    family = _VECTOR.get(language)
    if not family:
        return None
    width, operations = family
    kind = operations.get(feature.name)
    if not kind and feature.language == "rust":
        return _rust_operation(feature)
    if not kind or feature.signature != Signature(
        Type("bool", (width,)), (Param(Type("float", (width,))),)
    ):
        return None
    return kind, 1


def vector_mask(feature):
    """Only the measured boolean vectors, never a scalar reduction."""
    return (
        feature.stage == "compute"
        and feature.category == "function"
        and not feature.counterpart
        and (
            _operation(feature, building=True) is not None
            or _relation(feature) is not None
        )
        and bool(feature.signature.result.shape)
    )


def prepare(result, runtime, names, inputs, threads):
    """Seed only verified layouts and return the independent expected native words."""
    if (
        runtime not in ("vulkan-lavapipe", "opengl-llvmpipe")
        or (
            runtime == "opengl-llvmpipe"
            and (result.feature.language != "glsl" or result.into)
        )
        or names != ("fin",)
        or result.reference
        or result.feature.category != "function"
        or result.feature.stage != "compute"
    ):
        return None
    operation = _operation(result.feature)
    relation = _relation(result.feature)
    if not operation and not relation:
        return None

    import numpy as np

    if len(inputs) != 1 or inputs[0].dtype != np.float32 or inputs[0].ndim != 1:
        return None
    if relation:
        return _compare(relation, inputs[0], threads)
    kind, span = operation
    shape = result.feature.signature.result.shape
    width = shape[0] if shape else span
    if len(inputs[0]) < threads + width - 1 or (shape and result.feature.counterpart):
        return None
    return _classify(
        inputs[0], threads, kind, span, shape, rust=result.feature.language == "rust"
    )


def es_words(name, values, threads):
    """The linked ES host has already checked the exact signature and storage layout."""
    import numpy as np

    if name not in GLES or values.dtype != np.float32 or values.ndim != 1:
        return None
    if name in _RELATIONS:
        return _compare(name, values, threads)
    if len(values) < max(10, threads + 2):
        return None
    return _classify(values, threads, _GLSL[name], 1, (3,))


def _classify(values, threads, kind, span, shape, *, rust=False):
    import numpy as np

    # A uniform draw near zero yields only normal numbers. Exercise both
    # signs of zero, the smallest and largest normals, infinity and quiet NaN.
    words = values.view(np.uint32)
    cases = (0, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00001)
    words[:10:2] = cases
    words[1:10:2] = words[:10:2] | np.uint32(0x80000000)
    if rust and kind in ("normal", "subnormal"):
        # The native Rust method must distinguish both ends from zero and normal.
        words[10:14] = (1, 0x007FFFFF, 0x80000001, 0x807FFFFF)
    if shape:
        samples = _components(words, shape[0], threads)
    elif span > 1:
        # Invocation i loads fin[i:i+span]. Put each exceptional value by
        # itself in every component, including the last column of a Mat4.
        words[31], words[50] = 0x7FC00000, 0x7F800000
        samples = np.lib.stride_tricks.sliding_window_view(words, span)[:threads]
    else:
        samples = words[:threads]
    magnitude = samples & 0x7FFFFFFF
    infinity = 0x7F800000
    if kind == "nan":
        expected = magnitude > infinity
        if span > 1:
            expected = expected.any(axis=1)
    elif kind == "inf":
        expected = magnitude == infinity
    elif kind == "finite":
        expected = magnitude < infinity
        if span > 1:
            expected = expected.all(axis=1)
    elif kind == "subnormal":
        expected = (magnitude > 0) & (magnitude < 0x00800000)
    else:
        expected = (magnitude >= 0x00800000) & (magnitude < infinity)
    return expected.astype(np.uint32)


def check_native(expected, output, unwritten, threads, words):
    """An invalid native mask cannot establish a defect in the translation."""
    import numpy as np

    if output.shape != (threads * words,) or output.dtype != np.uint32:
        return False, {"reason": "incomplete native classification readback"}
    differing = np.flatnonzero(output[: len(expected)] != expected)
    if len(differing):
        i = int(differing[0])
        axis, lane = divmod(i, threads)
        component = f" (component {'xyz'[axis]})" if len(expected) > threads else ""
        return False, {
            "reason": (
                f"native classification at lane {lane} wrote {int(output[i])}, expected {int(expected[i])}{component}"
            )
        }
    if np.any(output[len(expected) :] != unwritten):
        return False, {
            "reason": "native classification wrote beyond its scalar result slots"
        }
    return True, {}
