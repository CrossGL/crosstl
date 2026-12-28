"""Typed OpenCL C math overloads which need more than a GLSL spelling."""

from ..semantics.opencl_intrinsics import APPROXIMATE_MATH, OPENCL_MATH
from .opencl_refusals import refuse
from .opencl_types import INT, value


def lower_math(gen, name, arguments):
    """Preserve an explicitly requested accuracy class and the secondary output of pointer-result functions."""
    if len(arguments) != OPENCL_MATH[name]:
        refuse(f"function: {name} takes {OPENCL_MATH[name]} arguments")
    first, t = gen.expression(arguments[0])
    if name == "nan":
        if not t.is_integer or t.value.kind != "u" or t.value.bits not in (16, 32, 64):
            refuse("function: nan takes an unsigned 16-, 32- or 64-bit payload")
        result = value("f", t.value.bits, t.lanes)
        gen.note_type(result)
        return f"nan({first})", result
    if not t.is_float:
        refuse(f"function: {name} requires floating-point input")
    if name in APPROXIMATE_MATH and t.value.bits != 32:
        refuse(f"function: {name} requires 32-bit floating-point input")
    if name in ("fract", "sincos", "lgamma_r"):
        output = INT.with_lanes(t.lanes) if name == "lgamma_r" else t
        return _with_output(gen, name, first, t, arguments[1], output)
    texts = [first]
    if len(arguments) >= 2:
        second, operand = gen.expression(arguments[1])
        expected = INT.with_lanes(t.lanes) if name in ("pown", "rootn") else t
        if operand != expected:
            refuse(f"function: {name} takes a matching second operand in every lane")
        texts.append(second)
    if name == "remquo":
        return _with_output(
            gen, name, ", ".join(texts), t, arguments[2], INT.with_lanes(t.lanes)
        )
    result = t.scalar() if name in ("fast_distance", "fast_length") else t
    return f"{name}({', '.join(texts)})", result


def _with_output(gen, name, operands, result, argument, output):
    """Pass an address where possible. Write a vector component through a private temporary."""
    after = []
    address = gen._reference_argument(name, argument, output, "out", "", [], after)
    call = f"{name}({operands}, {address})"
    if not after:
        return call, result
    returned = gen.temporary(argument, "result", result)
    return f"({returned} = {call}, {', '.join(after)}, {returned})", result
