"""Compound assignments that CUDA and HIP output write as ``x = helper(x, y)``.

A target that moves a pointer or an index is evaluated once, as an argument::

    a[i++] += v
    [&](auto& cgl_target, auto cgl_value) -> auto& {
        return cgl_target = cgl_float2_add(cgl_target, cgl_value); }(a[i++], v)
"""

from ..semantics.rewrite import is_pure

ARITHMETIC = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%"}
BITWISE = {"&=": "&", "|=": "|", "^=": "^", "<<=": "<<", ">>=": ">>"}


def lowered_compound_assignment(
    codegen, target_node, target, value_node, value, operator
):
    """The assignment through a helper, or ``None`` where C++ has the operator."""
    once = not is_pure(target_node)
    left, right = ("cgl_target", "cgl_value") if once else (target, value)
    operands = (target_node, left, value_node, right)
    result = None
    if operator in ARITHMETIC:
        result = codegen.lower_vector_binary_operation(*operands, ARITHMETIC[operator])
        if result is None and operator == "%=":
            result = codegen.lower_scalar_modulo_operation(*operands)
    elif operator in BITWISE:
        result = codegen.lower_vector_bitwise_operation(*operands, BITWISE[operator])
    if result is None:
        return None
    if not once:
        return f"{target} = {result}"
    return (
        "[&](auto& cgl_target, auto cgl_value) -> auto& "
        f"{{ return cgl_target = {result}; }}({target}, {value})"
    )
