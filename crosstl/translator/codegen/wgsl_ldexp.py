"""WGSL lowering of ``ldexp`` calls whose exponent is not the ``i32`` form WGSL takes.

WGSL declares ``ldexp(T, i32)`` and ``ldexp(vecN<T>, vecN<i32>)`` (WGSL section 17.5) and converts no argument.
Programs imported from HLSL also pass a float exponent, and any source may pass an unsigned exponent or a scalar one
next to a vector value. They are lowered as ``exponent_builtins`` lowers them for GLSL and Metal:

- an integer exponent of another signedness or component count is converted or splatted to the value's shape;
- a floating-point exponent means ``x * 2^e`` in HLSL, which DXC lowers to ``x * exp2(e)``; that is the lowering here
  too, so a fractional exponent keeps its meaning.

A float exponent is lowered even when the generator does not know the value's type, as for ``ldexp(frexp(x, e), e)`` or
a texture load. A vector exponent whose component count is not the value's is refused. These calls are written
unchanged: one whose exponent type is unknown, one with an integer exponent and a value of unknown type, and one with an
integer value.
"""

from __future__ import annotations

from ..ast import IdentifierNode
from ..refusals import WGSLRefusal

__all__ = ["is_ldexp_call", "wgsl_ldexp_call"]


def is_ldexp_call(codegen, call):
    """Whether ``call`` is the built-in ``ldexp`` with a value and an exponent."""
    function = call.function
    return (
        isinstance(function, IdentifierNode)
        and function.name == "ldexp"
        and len(call.arguments) == 2
        and not codegen.is_user_function_name(function.name)
    )


def wgsl_ldexp_call(codegen, call):
    """The WGSL expression of an ``ldexp`` call, written natively when the exponent needs no conversion."""
    (value_component, value_size), (component, size) = (
        _shape(codegen, argument) for argument in call.arguments
    )
    x, e = (codegen.generate_expression(argument) for argument in call.arguments)
    if value_component is None and component == "f32":
        return f"({x} * exp2({e}))"
    if value_component == "f32" and component in {"f32", "i32", "u32"}:
        if size not in {1, value_size}:
            raise WGSLRefusal(
                f"WGSL target cannot lower ldexp() of a {value_size}-component value "
                f"with a {size}-component exponent"
            )
        if component == "f32":
            return f"({x} * exp2({e}))"
        if (component, size) != ("i32", value_size):
            exponent = e if component == "i32" else f"{_i32(size)}({e})"
            if size != value_size:
                exponent = f"{_i32(value_size)}({exponent})"
            return f"ldexp({x}, {exponent})"
    return f"ldexp({x}, {e})"


def _i32(size):
    return "i32" if size == 1 else f"vec{size}<i32>"


def _shape(codegen, argument):
    """``(component, count)`` of a scalar or vector argument; the component is ``None`` for another type."""
    argument_type = codegen.expression_type(argument)
    return codegen.vector_shape(argument_type) or (
        codegen.scalar_type_name(argument_type),
        1,
    )
