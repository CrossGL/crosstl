"""CrossGL forms of the CUDA and HIP classification intrinsics ``__isinff``, ``__isnanf``, ``__finitef``, ``__signbitf``.

CUDA declares these device built-ins in ``crt/math_functions.h`` with an ``int`` result, and the ``bool`` functions of
``<cmath>`` (``isinf``, ``isnan``, ``isfinite``) call them (``crt/math_functions.hpp``). HIP declares the same functions
over OCML (``hip/amd_detail/amd_math_functions.h``). Each returns 1 when the test holds and 0 otherwise: nvcc writes
``selp.u32 %r, 1, 0`` after the comparison, and the sign-bit tests shift the sign bit down (``shr.u32 %r, %r, 31``).

CrossGL has the ``bool`` tests, so each intrinsic becomes the ``i32`` of its ``bool`` test. The operand passes
through the intrinsic's parameter type first (``f32`` for the ``f`` forms, ``f64`` for the others), as a call
argument does (C++ [expr.call]/7): ``__isinff`` of a double too large for a float is 1. The sign bit is the top bit
of the operand's representation, which ``floatBitsToUint`` and ``as_type<u64>`` read, so ``__signbitf(-0.0f)`` and
the sign of a NaN are kept.

``nanf("")`` and ``nan("")`` (C11 7.12.11.2) are the quiet NaN of their type, whose payload the string may give.
"""

__all__ = ["FLOAT_CLASSIFICATION_INTRINSICS", "format_float_classification_intrinsic"]

# name -> (parameter type, CrossGL text with ``{x}`` for the converted operand)
FLOAT_CLASSIFICATION_INTRINSICS = {
    "__isinff": ("f32", "i32(isinf({x}))"),
    "__isnanf": ("f32", "i32(isnan({x}))"),
    "__finitef": ("f32", "i32(isfinite({x}))"),
    "__signbitf": ("f32", "i32(floatBitsToUint({x}) >> 31u)"),
    "__isinf": ("f64", "i32(isinf({x}))"),
    "__isnan": ("f64", "i32(isnan({x}))"),
    "__finite": ("f64", "i32(isfinite({x}))"),
    "__signbit": ("f64", "i32(as_type<u64>({x}) >> 63u)"),
}


_NAN = 0x7FC00000


def _format_nan(name, argument):
    """The quiet NaN of ``nanf("payload")`` or ``nan("")``, or ``None`` for an argument that is not a literal."""
    text = str(argument).strip()
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        return None
    digits = text[1:-1]
    if name == "nan":
        return None if digits else f"f64(uintBitsToFloat({_NAN}u))"
    try:
        octal = digits[:1] == "0" and digits[1:].isdigit()
        payload = int(digits, 8 if octal else 0) if digits else 0
    except ValueError:
        payload = 0
    return f"uintBitsToFloat({_NAN | (payload & 0x3FFFFF)}u)"


def format_float_classification_intrinsic(name, args):
    """The CrossGL text of a classification intrinsic call, or ``None`` when ``name`` is not one with one argument."""
    if not isinstance(name, str):
        return None
    bare = name[2:] if name.startswith("::") else name
    if bare in ("nan", "nanf") and len(args) == 1:
        return _format_nan(bare, args[0])
    form = FLOAT_CLASSIFICATION_INTRINSICS.get(bare)
    if form is None or len(args) != 1:
        return None
    parameter_type, template = form
    return template.format(x=f"{parameter_type}({args[0]})")
