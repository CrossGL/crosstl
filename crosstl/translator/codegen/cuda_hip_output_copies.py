"""Calls whose ``out`` and ``inout`` arguments a C++ reference cannot bind to, for CUDA and HIP.

CUDA and HIP output passes ``out`` and ``inout`` arguments as C++ references. GLSL passes them by value-result
(GLSL 4.60 section 6.1.1): the argument may also be a matrix column or a swizzle, which this output reads as new
vectors, or a value of another type, and one variable may be passed to several parameters, each of which has a
value of its own until the call returns.

:func:`copied_output_call` writes such a call as a lambda that is called at once. The lambda copies the arguments
into locals of the parameter types, calls the function with them, and assigns them back in parameter order, so the
call can stand wherever an expression can and its arguments are evaluated once.

    [&]() { float2 cgl_out_0 = m[i]; auto cgl_value = f(cgl_out_0, x); m[i] = cgl_out_0; return cgl_value; }()

The parameters of Metal functions are references with an address space. They keep that meaning: two of them that
name one variable are bound to it directly.
"""

from __future__ import annotations

import copy

from ..ast import (
    ArrayAccessNode,
    ArrayType,
    AssignmentNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    PointerAccessNode,
    UnaryOpNode,
    VariableNode,
)
from .c_reference_parameters import (
    is_output_parameter,
    mismatched_output_arguments,
    multi_component_swizzle_arguments,
    output_argument_root,
    overlapping_output_arguments,
)
from .cuda_subscripts import matrix_column_output_arguments
from .generic_function_utils import generic_function_specialization_named

__all__ = ["copied_output_call", "unused_local_name", "with_fixed_indices"]


def copied_output_call(codegen, name, arguments, render, parameter_type, argument_type):
    """The text of a call of function ``name``, or ``None`` when references bind to all its ``arguments``.

    ``render`` writes the call for a list of arguments. ``parameter_type`` and ``argument_type`` return the target
    spelling of a parameter or argument.
    """
    if name in codegen.overloaded_function_names:
        return None
    callee = codegen.query_functions_by_name.get(
        name
    ) or generic_function_specialization_named(codegen, name)
    if callee is None or getattr(callee, "generic_params", None):
        return None
    parameters = getattr(callee, "parameters", getattr(callee, "params", [])) or []
    composed = [
        (
            composed_swizzle(codegen, argument)
            if is_output_parameter(parameter)
            else argument
        )
        for parameter, argument in zip(parameters, arguments)
    ] + list(arguments[len(parameters) :])
    changed = any(new is not old for new, old in zip(composed, arguments))
    arguments = composed
    positions = _copied_positions(
        codegen, parameters, arguments, parameter_type, argument_type
    )
    if not positions or any(
        isinstance(_declared_type(parameters[position]), ArrayType)
        for position in positions
    ):
        return render(arguments) if changed else None

    saved_types = dict(codegen.variable_types)
    statements, write_back, passed = [], [], list(arguments)
    try:
        for position in positions:
            parameter = parameters[position]
            target = with_fixed_indices(codegen, arguments[position], statements)
            if target is None:
                return None
            local = unused_local_name(codegen, "cgl_out")
            statements.append(_declaration(codegen, local, parameter, target))
            value = _converted(codegen, IdentifierNode(local), target)
            assignment = AssignmentNode(target, value)
            write_back.append(codegen.format_assignment_expression(assignment))
            passed[position] = IdentifierNode(local)
        call = render(passed)
    finally:
        codegen.variable_types.clear()
        codegen.variable_types.update(saved_types)
    if _returns_nothing(codegen, callee):
        statements += [call, *write_back]
    else:
        value = "cgl_value"
        if not _is_unused_name(codegen, value):
            value = unused_local_name(codegen, value)
        statements += [f"auto {value} = {call}", *write_back, f"return {value}"]
    return f"[&]() {{ {' '.join(f'{statement};' for statement in statements)} }}()"


def composed_swizzle(codegen, argument):
    """``v.z`` for the swizzle ``v.zw.x`` of a swizzle, which names the components of ``v`` itself."""
    while isinstance(argument, MemberAccessNode):
        _field, inner = _child(argument, "object_expr", "object")
        outer_lanes = codegen.member_swizzle_components(argument)
        lanes = codegen.member_swizzle_components(inner)
        if not outer_lanes or not lanes or len(lanes) < 2:
            break
        _field, base = _child(inner, "object_expr", "object")
        argument = MemberAccessNode(
            base, "".join(lanes["xyzw".index(lane)] for lane in outer_lanes)
        )
    return argument


def _declared_type(parameter):
    return getattr(parameter, "param_type", getattr(parameter, "vtype", None))


def _qualifiers(parameter):
    return {str(name).lower() for name in getattr(parameter, "qualifiers", None) or []}


def _returns_nothing(codegen, callee):
    returned = codegen.type_name_string(getattr(callee, "return_type", None))
    return returned in (None, "", "void")


def _copied_positions(codegen, parameters, arguments, parameter_type, argument_type):
    """The indices of the arguments that need a copy, in order."""
    positions = {
        position - 1
        for position in matrix_column_output_arguments(codegen, parameters, arguments)
    }
    positions |= {
        position - 1
        for position, _swizzle in multi_component_swizzle_arguments(
            parameters, arguments, codegen.member_swizzle_components
        )
    }
    positions |= {
        position - 1
        for position, _actual, _expected in mismatched_output_arguments(
            parameters, arguments, parameter_type, argument_type
        )
    }
    overlapping = set(overlapping_output_arguments(parameters, arguments))
    for index, (parameter, argument) in enumerate(zip(parameters, arguments)):
        if is_output_parameter(parameter) and output_argument_root(argument) in (
            overlapping
        ):
            positions.add(index)
    return sorted(positions)


def unused_local_name(codegen, stem):
    """The next ``stem_N`` that hides no variable, function, structure or enumerator of the program."""
    counters = codegen.__dict__.setdefault("_local_name_counters", {})
    while True:
        index = counters.get(stem, 0)
        counters[stem] = index + 1
        name = f"{stem}_{index}"
        if _is_unused_name(codegen, name):
            return name


def _is_unused_name(codegen, name):
    return not any(
        name in names
        for names in (
            codegen.variable_types,
            codegen.function_return_types,
            codegen.structs_by_name,
            codegen.enum_variant_constants.values(),
        )
    )


def with_fixed_indices(codegen, argument, statements):
    """``argument`` with each index and pointer held in a local, or ``None`` for an argument that is not a path of a
    variable or a pointer."""
    if isinstance(argument, IdentifierNode):
        return argument
    if isinstance(argument, UnaryOpNode) and argument.op == "*":
        return _with_fixed_pointer(codegen, argument, statements, "operand")
    if isinstance(argument, PointerAccessNode):
        return _with_fixed_pointer(codegen, argument, statements, "pointer_expr")
    if isinstance(argument, MemberAccessNode):
        fields = ("object_expr", "object")
    elif isinstance(argument, ArrayAccessNode):
        fields = ("array_expr", "array")
    else:
        return None
    _field, base = _child(argument, *fields)
    inner = with_fixed_indices(codegen, base, statements)
    if inner is None and isinstance(argument, ArrayAccessNode):
        inner = _pointer_local(codegen, base, statements)
    if inner is None:
        return None
    fixed = copy.copy(argument)
    _set_child(fixed, inner, *fields)
    if isinstance(argument, ArrayAccessNode):
        fields = ("index_expr", "index")
        _field, index = _child(argument, *fields)
        if not isinstance(index, LiteralNode):
            index_type = codegen.expression_result_type(index)
            local = _fixed_local(codegen, "cgl_index", index, statements)
            codegen.register_variable_type(local.name, index_type or "int")
            _set_child(fixed, local, *fields)
    return fixed


def _with_fixed_pointer(codegen, argument, statements, field):
    """A dereference whose pointer is held in a local, unless it is a variable."""
    pointer = getattr(argument, field)
    if isinstance(pointer, IdentifierNode):
        return argument
    local = _pointer_local(codegen, pointer, statements)
    if local is None:
        return None
    fixed = copy.copy(argument)
    setattr(fixed, field, local)
    return fixed


def _pointer_local(codegen, pointer, statements):
    """A local that holds the value of the expression ``pointer``, or ``None`` when that is not a pointer."""
    pointer_type = codegen.expression_result_type(pointer)
    if codegen.array_access_element_type(pointer_type) is None:
        return None
    local = _fixed_local(codegen, "cgl_pointer", pointer, statements)
    codegen.register_variable_type(local.name, pointer_type)
    return local


def _fixed_local(codegen, stem, value, statements):
    name = unused_local_name(codegen, stem)
    statements.append(f"const auto {name} = {codegen.visit(value)}")
    return IdentifierNode(name)


def _set_child(node, child, *names):
    """Store ``child`` under each of its ``names``: a node keeps one child under several, and CUDA and HIP output
    read different ones."""
    for name in names:
        if hasattr(node, name):
            setattr(node, name, child)


def _child(node, *names):
    return next((name, getattr(node, name)) for name in names if hasattr(node, name))


def _converted(codegen, value, like):
    """``value`` as a value of the type of ``like``."""
    expected = codegen.type_name_string(codegen.expression_result_type(like))
    actual = codegen.type_name_string(codegen.expression_result_type(value))
    # An inferred pointee can still be spelled auto here. Its assignment
    # converts the value, but C++17 does not allow an auto(value) cast.
    if not expected or expected == "auto" or not actual or expected == actual:
        return value
    return FunctionCallNode(IdentifierNode(expected), [value])


def _declaration(codegen, local, parameter, target):
    """The local for ``parameter``, which starts as the argument unless the parameter is only written."""
    declared = _declared_type(parameter)
    codegen.register_variable_type(local, declared)
    value = _converted(codegen, target, IdentifierNode(local))
    if "out" in _qualifiers(parameter) and "in" not in _qualifiers(parameter):
        value = None
    return codegen.format_variable_declaration(
        VariableNode(local, declared, initial_value=value)
    )
