"""Compound assignments that CUDA and HIP output write as ``x = helper(x, y)``.

A target with a side effect does not get here: see ``assignment_with_target_once`` in ``cuda_hip_assignment_values``.
"""

ARITHMETIC = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%"}
BITWISE = {"&=": "&", "|=": "|", "^=": "^", "<<=": "<<", ">>=": ">>"}


def lowered_compound_assignment(
    codegen, target_node, target, value_node, value, operator
):
    """The assignment through a helper, or ``None`` where C++ has the operator."""
    operands = (target_node, target, value_node, value)
    result = None
    if operator in ARITHMETIC:
        result = codegen.lower_vector_binary_operation(*operands, ARITHMETIC[operator])
        if result is None and operator == "%=":
            result = codegen.lower_scalar_modulo_operation(*operands)
    elif operator in BITWISE:
        result = codegen.lower_vector_bitwise_operation(*operands, BITWISE[operator])
    return None if result is None else f"{target} = {result}"
