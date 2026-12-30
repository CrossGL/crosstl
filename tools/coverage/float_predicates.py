"""Verify the scalar words stored by floating-point classification probes."""

from __future__ import annotations

from .model import Param, Signature, Type

# Each row of the mask buffer holds one component across all invocations.
_VECTOR = {
    "glsl": (3, {"isinf": "inf", "isnan": "nan"}),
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
        and _operation(feature, building=True) is not None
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
    if not operation:
        return None
    kind, span = operation
    shape = result.feature.signature.result.shape

    import numpy as np

    if len(inputs) != 1 or inputs[0].dtype != np.float32 or inputs[0].ndim != 1:
        return None
    width = shape[0] if shape else span
    if len(inputs[0]) < threads + width - 1 or (shape and result.feature.counterpart):
        return None

    # A uniform draw near zero yields only normal numbers. Exercise both
    # signs of zero, the smallest and largest normals, infinity and quiet NaN.
    words = inputs[0].view(np.uint32)
    cases = (0, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00001)
    words[:10:2] = cases
    words[1:10:2] = words[:10:2] | np.uint32(0x80000000)
    if result.feature.language == "rust" and kind in ("normal", "subnormal"):
        # The native Rust method must distinguish both ends from zero and normal.
        words[10:14] = (1, 0x007FFFFF, 0x80000001, 0x807FFFFF)
    if shape:
        samples = np.lib.stride_tricks.sliding_window_view(words, shape[0])[
            :threads
        ].T.ravel()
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
