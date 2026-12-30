"""HLSL ``out`` and ``inout`` arguments that are elements of GLSL buffer blocks.

CrossGL follows GLSL for ``out`` and ``inout`` parameters (OpenGL Shading Language 4.60, section 6.1.1, "Function
Calling Conventions"): every argument is evaluated once, at call time, from left to right; an ``inout`` argument's
value is copied in, and each ``out`` or ``inout`` l-value is written with the parameter's value when the function
returns. HLSL ``out`` and ``inout`` parameters are copy-in/copy-out too, but they need an l-value argument.

The DirectX generator holds a GLSL buffer block as a ``RWByteAddressBuffer``, so an element of it is read through
``Load`` and written through ``Store`` (HLSL intrinsic reference, "RWByteAddressBuffer::Load" and "::Store"); the
element is no l-value. ``grow(block.values[i], 3)`` with ``void grow(inout float x, int k)`` became
``grow(asfloat(block.Load(i * 4)), 3)``, which DXC rejects ("no matching function for call to 'grow'").

:func:`generate_hlsl_buffer_block_reference_call_statement` lowers a call statement whose writable arguments name
such elements to the copies GLSL describes: the element's indices are fixed in temporaries
(``hlsl_stabilize_inout_lvalue``), each ``inout`` element is loaded into a local, the call takes the locals, and
each local is stored back through the buffer block store, in argument order (GLSL leaves the order of the copies
back undefined). Every argument must be free of side effects, because the copies are made before the call
evaluates its other arguments. :func:`refuse_hlsl_buffer_block_reference_argument` refuses
the same argument in any other position, such as inside an expression, where no statements can run after the call.
"""

from __future__ import annotations

import copy

from ..ast import (
    AssignmentNode,
    ExpressionStatementNode,
    FunctionCallNode,
    IdentifierNode,
)
from .buffer_block_diagnostics import BufferBlockUnsupportedError
from .directx_values import DirectXContextualConversionError
from .glsl_buffer_block_arrays import glsl_buffer_matrix_column_access
from .hlsl_buffer_block_atomic_values import (
    generate_hlsl_buffer_block_atomic_value_assignment,
)
from .hlsl_buffer_component_stores import buffer_component_access

__all__ = [
    "generate_hlsl_buffer_block_assignment",
    "generate_hlsl_buffer_block_reference_assignment",
    "generate_hlsl_buffer_block_reference_call_statement",
    "generate_hlsl_buffer_block_reference_declaration",
    "hlsl_buffer_block_reference_access",
    "refuse_hlsl_buffer_block_reference_argument",
    "store_hlsl_value_in_block",
]

_WRITABLE = frozenset({"out", "inout"})


def hlsl_buffer_block_reference_access(codegen, argument):
    """``(access, value type)`` of the buffer block element or vector components ``argument`` names, or None."""
    if not (
        getattr(codegen, "lowered_glsl_buffer_blocks", None)
        or getattr(codegen, "current_glsl_buffer_block_parameters", None)
    ):
        return None
    access = codegen.glsl_buffer_block_array_access(argument)
    if access is None:
        access = codegen.glsl_buffer_block_member_access(argument)
        if access is not None and access.get("runtime_array"):
            access = None
    if access is not None:
        return (access, access["type"]) if access.get("type") else None
    access = glsl_buffer_matrix_column_access(
        codegen, argument
    ) or buffer_component_access(codegen, argument)
    value_type = codegen.expression_result_type(argument) if access else None
    return (access, value_type) if value_type else None


def _writable_qualifier(codegen, parameter):
    qualifiers = set(codegen.hlsl_parameter_qualifiers(parameter)) & _WRITABLE
    if not qualifiers:
        return None
    return "inout" if "inout" in qualifiers else "out"


def _parameters(codegen, call, arguments):
    name = codegen.function_call_name(call)
    if not name:
        return None
    try:
        function = codegen.resolve_hlsl_function_overload(
            name, arguments, call_node=call
        )
    except DirectXContextualConversionError:
        return None
    if function is None:
        return None
    return list(getattr(function, "parameters", getattr(function, "params", [])) or [])


def _refusal(detail):
    return BufferBlockUnsupportedError(
        "directx",
        "writable argument",
        f"an element passed to an out or inout parameter {detail}; HLSL holds the block as a "
        "RWByteAddressBuffer, whose elements are no l-values, so the element is copied around the call",
    )


def _copies(codegen, expression):
    """``(arguments, [(index, qualifier, value type)])`` of a call's copied arguments, or None."""
    if not isinstance(expression, FunctionCallNode):
        return None
    arguments = list(
        getattr(expression, "arguments", getattr(expression, "args", [])) or []
    )
    parameters = _parameters(codegen, expression, arguments)
    if not parameters or len(parameters) != len(arguments):
        return None
    copies = []
    for index, (argument, parameter) in enumerate(zip(arguments, parameters)):
        qualifier = _writable_qualifier(codegen, parameter)
        if qualifier is None:
            continue
        reference = hlsl_buffer_block_reference_access(codegen, argument)
        if reference is not None:
            copies.append((index, qualifier, reference[1]))
    if not copies:
        return None
    if any(
        codegen.hlsl_expression_has_observable_side_effects(
            argument,
            allow_integer_constructors=True,
            allow_numeric_constructors=True,
            allow_buffer_loads=True,
        )
        for argument in arguments
    ):
        raise _refusal(
            "is copied in before the call evaluates its other arguments, and an argument has side effects"
        )
    return arguments, copies


def _lower(codegen, expression, indent, render):
    """The copies around ``render(call)``, the statement code of the call with each copied argument replaced."""
    found = _copies(codegen, expression)
    if found is None:
        return None
    arguments, copies = found
    indent_str = "    " * indent
    code = ""
    replaced = list(arguments)
    stores = []
    for index, qualifier, value_type in copies:
        mapped_type = codegen.map_type(value_type)
        assignments, element = codegen.hlsl_stabilize_inout_lvalue(
            expression,
            arguments[index],
            mapped_type,
            operation="buffer block reference argument",
            reason="buffer-block-reference-unstable-lvalue",
        )
        code += "".join(f"{indent_str}{assignment};\n" for assignment in assignments)
        temporary = codegen.next_hlsl_temp_variable("reference")
        codegen.local_variable_types[temporary] = value_type
        if qualifier == "inout":
            loaded = codegen.generate_expression_with_expected(element, None)
            code += f"{indent_str}{mapped_type} {temporary} = {loaded};\n"
        else:
            code += f"{indent_str}{mapped_type} {temporary};\n"
        replaced[index] = IdentifierNode(temporary)
        stores.append((element, temporary))

    call = copy.copy(expression)
    call.arguments = call.args = replaced
    body, after = render(call)
    code += body
    for element, temporary in stores:
        store = codegen.generate_glsl_buffer_block_store(
            element, IdentifierNode(temporary), "="
        )
        code += codegen.generate_statement_code(store, indent)
    return code + after


def generate_hlsl_buffer_block_reference_call_statement(codegen, expression, indent):
    """HLSL for a call statement that passes buffer block elements to ``out``/``inout`` parameters, else None."""
    return _lower(
        codegen,
        expression,
        indent,
        lambda call: (
            codegen.generate_statement(ExpressionStatementNode(call), indent),
            "",
        ),
    )


def generate_hlsl_buffer_block_reference_assignment(codegen, stmt, indent):
    """HLSL for ``target op= call`` when the call copies buffer block elements, else None.

    The call's result is held in a local until the copies are stored back, so that an assignment to one of the
    copied elements comes after its copy back, as in GLSL, where the call returns before the assignment.
    """
    target = getattr(stmt, "target", getattr(stmt, "left", None))
    value = getattr(stmt, "value", getattr(stmt, "right", None))
    operator = getattr(stmt, "operator", "=")

    def render(call):
        # Typed only once the call is known to copy buffer elements: typing any other value can refuse it.
        result_type = codegen.expression_result_type(value)
        if not result_type:
            raise _refusal("is in a call whose result type is unknown")
        result = codegen.next_hlsl_temp_variable("reference_result")
        codegen.local_variable_types[result] = result_type
        rendered = codegen.generate_expression_with_expected(call, result_type)
        indent_str = "    " * indent
        return (
            f"{indent_str}{codegen.map_type(result_type)} {result} = {rendered};\n",
            codegen.generate_statement(
                AssignmentNode(target, IdentifierNode(result), operator), indent
            ),
        )

    return _lower(codegen, value, indent, render)


def generate_hlsl_buffer_block_assignment(codegen, record_stmt, assignment, indent):
    """HLSL for an assignment whose value copies buffer block elements or is a buffer block atomic, else None.

    ``record_stmt`` is the statement whose integer constants an atomic assignment records: the assignment itself,
    or the expression statement that holds it.
    """
    reference = generate_hlsl_buffer_block_reference_assignment(
        codegen, assignment, indent
    )
    if reference is not None:
        return reference
    atomic = generate_hlsl_buffer_block_atomic_value_assignment(
        codegen, assignment, indent
    )
    if atomic is None:
        return None
    return codegen.hlsl_record_generated_statement_int_constants(record_stmt, atomic)


def generate_hlsl_buffer_block_reference_declaration(codegen, stmt, indent):
    """HLSL for a local declaration initialized by a call that copies buffer block elements, else None."""
    initializer = getattr(stmt, "initial_value", None)

    def render(call):
        declaration = copy.copy(stmt)
        declaration.initial_value = call
        return codegen.generate_statement(declaration, indent), ""

    return _lower(codegen, initializer, indent, render)


def refuse_hlsl_buffer_block_reference_argument(codegen, argument):
    """Refuse a buffer block element bound to a writable parameter outside a call statement."""
    if hlsl_buffer_block_reference_access(codegen, argument) is None:
        return
    raise _refusal(
        "needs a call statement of its own, so that the copy back can follow the call"
    )


def store_hlsl_value_in_block(
    codegen, target, target_type, rendered, indent, operator="="
):
    """Statements that store the HLSL text ``rendered`` in ``target``, an element of a block held as bytes."""
    name = codegen.next_hlsl_temp_variable("stored_value")
    codegen.local_variable_types[name] = target_type
    declaration = codegen.hlsl_aggregate_conditional_declaration(target_type, name)
    store = codegen.generate_glsl_buffer_block_store(
        target, IdentifierNode(name), operator
    )
    return f"{'    ' * indent}{declaration} = {rendered};\n" + (
        codegen.generate_statement_code(store, indent)
    )
