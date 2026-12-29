"""Verify the scalar words stored by floating-point classification probes."""

from __future__ import annotations

from .model import Param, Signature, Type

# Each of these vector overloads writes the first boolean component to outp[i].
_VECTOR = {
    "glsl": (3, {"isinf": "inf", "isnan": "nan"}),
    "spirv": (3, {"OpIsInf": "inf", "OpIsNan": "nan"}),
    "hlsl": (
        2,
        {"isfinite": "finite", "isinf": "inf", "isnan": "nan", "isnormal": "normal"},
    ),
    "slang": (2, {"isfinite": "finite", "isinf": "inf", "isnan": "nan"}),
}


def _operation(feature):
    family = _VECTOR.get(feature.language)
    if not family:
        return None
    width, operations = family
    kind = operations.get(feature.name)
    if not kind or feature.signature != Signature(
        Type("bool", (width,)), (Param(Type("float", (width,))),)
    ):
        return None
    return kind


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
    kind = _operation(result.feature)
    if not kind:
        return None

    import numpy as np

    # A uniform draw near zero yields only normal numbers. Exercise both
    # signs of zero, the smallest and largest normals, infinity and quiet NaN.
    # Exclude subnormals, which the device may flush to zero.
    words = inputs[0].view(np.uint32)
    cases = (0, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00001)
    words[:10:2] = cases
    words[1:10:2] = words[:10:2] | np.uint32(0x80000000)
    magnitude = words[:threads] & 0x7FFFFFFF
    infinity = 0x7F800000
    if kind == "nan":
        expected = magnitude > infinity
    elif kind == "inf":
        expected = magnitude == infinity
    elif kind == "finite":
        expected = magnitude < infinity
    else:
        expected = (magnitude >= 0x00800000) & (magnitude < infinity)
    return expected.astype(np.uint32)


def check_native(expected, output, unwritten):
    """An invalid native mask cannot establish a defect in the translation."""
    import numpy as np

    if len(output) < len(expected):
        return False, {"reason": "incomplete native classification readback"}
    differing = np.flatnonzero(output[: len(expected)] != expected)
    if len(differing):
        i = int(differing[0])
        return False, {
            "reason": (
                f"native classification at lane {i} wrote {int(output[i])}, expected {int(expected[i])}"
            )
        }
    if np.any(output[len(expected) :] != unwritten):
        return False, {
            "reason": "native classification wrote beyond its scalar result slots"
        }
    return True, {}
