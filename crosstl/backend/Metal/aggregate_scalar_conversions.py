"""Conversions from a Metal aggregate to a scalar through its conversion operators.

Copy-initializing, assigning, passing or returning a scalar from a class value calls the class's non-explicit conversion
function and then applies a standard conversion to the destination type ([dcl.init.general]/16.7,
[class.conv.fct]). A compound assignment ``x op= y`` behaves as ``x = x op y``, so a class operand of a built-in
``op`` is converted the same way ([expr.ass]/6, [over.built]), and ``p += y`` on a pointer needs an integral ``y``
([expr.add]). A condition, and an operand of ``!``, ``&&`` or ``||``, converts to ``bool`` ([conv]/4), a subscript and
the operand of a unary operator through the only conversion there is. Struct-member lowering turns each conversion operator into a free helper named
``Struct__operator_<type>`` (``metal_lowered_readonly_scalar_conversion``). These functions find that helper for an
operand whose type is an aggregate and return the rendered call, so code generators receive a scalar instead of
the aggregate.
"""

from __future__ import annotations

import re
from collections import Counter

from ...translator.codegen.type_query_memo import scoped_type_query
from ...translator.structure_conversions import (
    StructureFieldValue,
    registered_structure_conversion_for_identity,
)
from .free_operator_names import operator_label
from .MetalAst import BinaryOpNode, UnaryOpNode
from .name_patterns import any_name

# Struct-member lowering marks the receiver of an operator that it wrote out of a conversion template, and of one that
# only a condition or a cast calls.
DEDUCED_CONVERSION = "crosstl_deduced_conversion"
EXPLICIT_CONVERSION = "crosstl_explicit_conversion"

_COMPOUND_SCALAR_OPERATORS = {
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "<<=",
    ">>=",
    "&=",
    "|=",
    "^=",
}
_POINTER_COMPOUND_OPERATORS = {"+=", "-="}


def _scalar_type(codegen, metal_type) -> bool:
    descriptor = codegen.metal_source_overload_type_descriptor(metal_type)
    return descriptor is not None and descriptor[0] == "scalar"


def _integral_scalar_type(codegen, metal_type) -> bool:
    normalized = codegen.normalized_metal_type(codegen.resolve_type_alias(metal_type))
    return normalized in {
        "bool",
        "char",
        "uchar",
        "short",
        "ushort",
        "int",
        "uint",
        "long",
        "ulong",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int32_t",
        "uint32_t",
        "int64_t",
        "uint64_t",
        "size_t",
    }


def aggregate_scalar_conversion(codegen, target_type, value, operator="="):
    """Return ``(helper, converted_type)`` when ``value`` converts to ``target_type``.

    ``operator`` is ``=`` for initialization, assignment and return, or a compound assignment operator. The value
    must have an aggregate type with one readonly scalar conversion helper, or with one that gives the destination's
    type, and the destination must be a scalar, or a pointer for ``+=`` and ``-=`` with an integral converted type.
    """
    if not target_type or value is None:
        return None
    if operator != "=" and operator not in _COMPOUND_SCALAR_OPERATORS:
        return None
    target_value = codegen.metal_source_overload_value_type(target_type)
    if target_value is None:
        return None
    destination_is_scalar = _scalar_type(codegen, target_value)
    if not destination_is_scalar and (
        operator not in _POINTER_COMPOUND_OPERATORS
        or codegen.metal_pointer_pointee_type_once(target_type) is None
    ):
        return None
    try:
        value_type = codegen.metal_source_overload_value_type(
            codegen.expression_metal_type(value)
        )
    except ValueError:
        # An operand whose type cannot be resolved is diagnosed by the regular
        # expression path, which knows the construct being lowered.
        return None
    if value_type is None:
        return None
    resolved_value = codegen.normalized_metal_type(
        codegen.resolve_type_alias(value_type)
    )
    if resolved_value not in codegen.struct_member_types:
        return None
    destination_is_pointer = not destination_is_scalar
    candidates = _implicit(codegen, value_type, value)
    if len(candidates) > 1 and operator == "=":
        found = _exact_conversions(codegen, candidates, target_value)
        if len(found) != 1:
            _refuse_ambiguous(codegen, target_value, value_type, candidates, value)
        candidates = found
    if len(candidates) != 1:
        return None
    helper, converted_type = candidates[0]
    if destination_is_pointer and not _integral_scalar_type(codegen, converted_type):
        return None
    return helper, converted_type


def _implicit(codegen, value_type, value):
    """The conversions of ``value_type`` to scalars that need no cast."""
    return [
        candidate
        for candidate in codegen.metal_lowered_readonly_scalar_conversions(
            value_type, value
        )
        if not getattr(candidate[0], "is_explicit_conversion", False)
    ]


def _refuse_ambiguous(codegen, target_type, value_type, candidates, value):
    from .MetalCrossGLCodeGen import MetalSourceOverloadResolutionError

    raise MetalSourceOverloadResolutionError(
        str(target_type),
        [str(value_type)],
        [str(getattr(function, "name", "")) for function, _result in candidates],
        "the aggregate has several readonly scalar conversions and none returns the target type exactly",
        getattr(value, "source_location", None),
    )


def _exact_conversions(codegen, candidates, target_type):
    """The ``candidates`` that return exactly ``target_type``."""
    identity = codegen.metal_source_overload_type_identity(target_type)
    return [
        candidate
        for candidate in candidates
        if codegen.metal_source_overload_type_identity(candidate[1]) == identity
    ]


def render_aggregate_scalar_conversion(
    codegen, target_type, value, operator, is_main
) -> str | None:
    """Render ``value`` converted for a scalar destination, or return ``None``."""
    conversion = aggregate_scalar_conversion(codegen, target_type, value, operator)
    if conversion is None:
        return _registered_scalar_conversion(
            codegen, target_type, value, operator, is_main
        )
    helper, converted_type = conversion
    name = codegen.sanitize_identifier(codegen.function_output_name(helper))
    rendered = f"{name}({codegen.generate_expression(value, is_main)})"
    if operator != "=":
        return rendered
    target_value = codegen.metal_source_overload_value_type(target_type)
    if codegen.normalized_metal_type(
        codegen.resolve_type_alias(target_value)
    ) != codegen.normalized_metal_type(codegen.resolve_type_alias(converted_type)):
        rendered = f"{codegen.map_type(target_value)}({rendered})"
    return rendered


_BUILTIN_BINARY_OPERATORS = {
    "+",
    "-",
    "*",
    "/",
    "%",
    "<<",
    ">>",
    "&",
    "|",
    "^",
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
}


def _aggregate_conversions(codegen, expression):
    """The scalar conversion helper of each operand, or ``None`` unless both operands are convertible aggregates."""
    conversions = []
    for operand in (expression.left, expression.right):
        metal_type = codegen.metal_source_overload_value_type(
            codegen.expression_metal_type(operand)
        )
        if (
            metal_type is None
            or codegen.normalized_metal_type(codegen.resolve_type_alias(metal_type))
            not in codegen.struct_member_types
        ):
            return None
        conversion = codegen.metal_lowered_readonly_scalar_conversion(
            metal_type, operand
        )
        if conversion is None:
            return None
        conversions.append(conversion)
    return conversions


def _free_operator_labels(codegen) -> frozenset:
    """The labels of the operators that the program declares as free functions, found again when it gets functions."""
    declared = codegen.user_function_overloads_by_name
    known = getattr(codegen, "free_operator_labels", None)
    if known is None or known[0] is not declared or known[1] != len(declared):
        prefix = codegen.metal_free_operator_helper_prefix
        labels = frozenset(
            name[len(prefix) :].partition("__")[0]
            for name in declared
            if name.startswith(prefix)
        )
        known = codegen.free_operator_labels = (declared, len(declared), labels)
    return known[2]


@scoped_type_query
def binary_operand_conversions(codegen, expression):
    """Find the two conversion helpers for a built-in binary operator, if any.

    Choosing a conversion and rejecting an unrepresentable operator both inspect the same operand
    types. Share those queries only until the choice is made, before either operand is rendered.
    """
    operands = (expression.left, expression.right)
    plan = codegen.metal_builtin_lowered_conversion_plan(expression.op, operands)
    if plan is not None:
        return plan[0]

    # With no source operator, the built-in comparison of two converted aggregates is the only
    # candidate ([over.match.oper]/3, [over.built]).
    if (
        expression.op in {"==", "!=", "<", "<=", ">", ">="}
        and expression.op not in codegen.unread_operators
        and operator_label(expression.op, 2) not in _free_operator_labels(codegen)
    ):
        conversions = _aggregate_conversions(codegen, expression)
        if conversions is not None:
            return tuple(helper for helper, _type in conversions)
    location = getattr(expression, "source_location", None)
    refuse_aggregate_builtin_operation(codegen, expression, location)
    refuse_structure_operator(codegen, expression.op, operands, location)
    return None


def refuse_aggregate_builtin_operation(codegen, expression, source_location=None):
    """Raise when a built-in operator would be emitted for two convertible aggregates.

    No built-in operator accepts two class operands ([over.built]). When both classes convert to scalars, the
    expression means either a source operator template, which is an exact match and wins, or the built-in operator
    after both conversions ([over.match.oper], [over.ics.rank]). Reaching the built-in rendering path means no
    materialized operator was found, and the code generator cannot tell whether an unmaterialized template would
    have been selected, so the expression is refused instead of being emitted verbatim.
    """
    if expression.op not in _BUILTIN_BINARY_OPERATORS:
        return
    if _aggregate_conversions(codegen, expression) is None:
        return
    types = [
        codegen.metal_source_overload_value_type(codegen.expression_metal_type(operand))
        for operand in (expression.left, expression.right)
    ]
    from .MetalCrossGLCodeGen import MetalSourceOverloadResolutionError

    raise MetalSourceOverloadResolutionError(
        f"operator {expression.op}",
        types,
        [],
        "both aggregate operands convert to scalars, but no materialized source "
        "operator matches them, so the selected operator is unknown",
        source_location,
    )


def refuse_structure_operator(codegen, operator, operands, source_location=None):
    """Raise when a built-in ``operator`` would be emitted for a structure of the program.

    No built-in operator takes a class ([over.built]), so the source means an operator the structure or the program
    defines and that import could not turn into a helper. Written as it stands, HLSL adds the members instead.
    """
    types = [_program_structure(codegen, operand) for operand in operands]
    if not any(types):
        return
    from .MetalCrossGLCodeGen import MetalSourceOverloadResolutionError

    raise MetalSourceOverloadResolutionError(
        f"operator {operator}",
        [
            str(name or codegen.expression_metal_type(operand))
            for name, operand in zip(types, operands)
        ],
        [],
        "no operator of the program that takes these operands could be imported as a function, and a structure has "
        "no built-in operators",
        source_location,
    )


def _program_structure(codegen, operand) -> str | None:
    try:
        value_type = codegen.expression_metal_type(operand)
    except ValueError:
        return None
    if (
        value_type is None
        or codegen.metal_pointer_pointee_type_once(value_type) is not None
    ):
        return None
    if codegen.metal_lowered_readonly_scalar_conversions(value_type):
        return None
    name = codegen.normalized_metal_type(codegen.resolve_type_alias(value_type))
    if name not in codegen.struct_member_types or _registered_structure_value(
        codegen, value_type
    ):
        return None
    return name


def _registered_scalar_conversion(codegen, target_type, value, operator, is_main):
    """The member that a registered structure gives when it initializes a scalar, or ``None``.

    Its conversion operator is no helper, because the contract (``crosstl.translator.structure_conversions``) names the
    member: ``complex64_t`` gives its real part.
    """
    if not codegen.registered_scalar_fields or operator != "=":
        return None
    target_value = codegen.metal_source_overload_value_type(target_type)
    if not target_value or not _scalar_type(codegen, target_value):
        return None
    try:
        value_type = codegen.metal_source_overload_value_type(
            codegen.expression_metal_type(value)
        )
    except ValueError:
        return None
    if (
        not value_type
        or value_type.endswith("*")
        or codegen.metal_lowered_readonly_scalar_conversions(value_type)
    ):
        return None
    field = _registered_scalar_field(codegen, value_type)
    if field is None:
        return None
    rendered = f"({codegen.generate_expression(value, is_main)}).{field.name}"
    if codegen.normalized_metal_type(
        codegen.resolve_type_alias(target_value)
    ) != codegen.normalized_metal_type(field.type_name):
        rendered = f"{codegen.map_type(target_value)}({rendered})"
    return rendered


def _registered_structure_value(codegen, value_type) -> bool:
    resolved = codegen.normalized_metal_type(codegen.resolve_type_alias(value_type))
    return any(
        registered_structure_conversion_for_identity(identity) is not None
        for identity in (resolved, codegen.map_type(resolved))
    )


def render_explicit_aggregate_scalar_conversion(
    codegen, target_type, arguments, is_main, source_location=None
) -> str | None:
    """Render an explicit conversion of an aggregate to a scalar through its conversion helper.

    ``T(value)``, ``T{value}`` and ``(T)value`` with a scalar ``T`` and a class-typed ``value`` direct-initialize
    ``T``, so the class's conversion functions are the candidates and the one whose result needs the best standard
    conversion to ``T`` is selected ([dcl.init.general]/16.7, [over.match.conv], [over.ics.rank]). A conversion
    reached only after member lowering, such as one in a function template first instantiated from a member of a
    struct template, still names the source aggregate here, while its operator now exists only as the free helper
    ``Struct__operator_<type>``. A helper returning exactly ``T`` is chosen; otherwise the single helper is called
    and its result converted to ``T``. Several inexact helpers, or none, raise instead of emitting a scalar
    constructor over a struct value, which no target accepts.

    A value whose type is the representation of a registered structure conversion contract
    (``crosstl.translator.structure_conversions``) and that has no lowered helper keeps the scalar constructor:
    every code generator lowers that constructor through the contract's value conversion, as it did before this
    lowering existed.
    """
    arguments = list(arguments or [])
    if len(arguments) != 1 or arguments[0] is None:
        return None
    target_value = codegen.metal_source_overload_value_type(target_type)
    if target_value is None or not _scalar_type(codegen, target_value):
        return None
    value = arguments[0]
    try:
        value_type = codegen.metal_source_overload_value_type(
            codegen.expression_metal_type(value)
        )
    except ValueError:
        # The regular expression path diagnoses an operand it cannot type.
        return None
    if value_type is None or str(value_type).rstrip().endswith("*"):
        # A pointer to an object converts to bool by itself.
        return None
    if (
        codegen.normalized_metal_type(codegen.resolve_type_alias(value_type))
        not in codegen.struct_member_types
    ):
        return None
    candidates = codegen.metal_lowered_readonly_scalar_conversions(value_type, value)
    if not candidates and _registered_structure_value(codegen, value_type):
        return None
    target_identity = codegen.metal_source_overload_type_identity(target_value)
    selected = _exact_conversions(codegen, candidates, target_value) or candidates
    if len(selected) != 1:
        from .MetalCrossGLCodeGen import MetalSourceOverloadResolutionError

        raise MetalSourceOverloadResolutionError(
            str(target_type),
            [str(value_type)],
            [str(getattr(function, "name", "")) for function, _result in candidates],
            (
                "the aggregate has several readonly scalar conversions and none "
                "returns the target type exactly"
                if selected
                else "the aggregate has no readonly scalar conversion helper"
            ),
            source_location,
        )
    helper, converted_type = selected[0]
    name = codegen.sanitize_identifier(codegen.function_output_name(helper))
    rendered = f"{name}({codegen.generate_expression(value, is_main)})"
    if codegen.metal_source_overload_type_identity(converted_type) != target_identity:
        rendered = f"{codegen.map_type(target_value)}({rendered})"
    return rendered


_TRUTH_VALUES = {"==", "!=", "<", "<=", ">", ">=", "&&", "||"}


def _names_value(expression) -> bool:
    """Whether ``expression`` may have a class type: a comparison, a negation or a literal has not."""
    if isinstance(expression, BinaryOpNode):
        return expression.op not in _TRUTH_VALUES
    if isinstance(expression, UnaryOpNode):
        return expression.op == "*"
    return not isinstance(expression, str)


def render_condition(codegen, expression, is_main, form="condition") -> str | None:
    """Contextually convert a profiled float or a class with a conversion operator."""
    if expression is not None and form in codegen.binary32_boolean_conversion_profile:
        converted = codegen.profiled_boolean_value(expression, form, is_main)
        if converted is not None:
            return converted
    if expression is None or not _names_value(expression):
        return None
    return render_explicit_aggregate_scalar_conversion(
        codegen,
        "bool",
        [expression],
        is_main,
        getattr(expression, "source_location", None),
    )


def generate_condition(codegen, expression, is_main) -> str:
    """``expression`` where the source needs a truth value."""
    converted = render_condition(codegen, expression, is_main)
    if converted is not None:
        return converted
    return codegen.generate_expression(expression, is_main)


def render_converted_operand(codegen, expression, is_main) -> str | None:
    """``expression``, the operand of a unary operator or a subscript, through the only implicit scalar conversion of its
    class, or ``None``.
    """
    if expression is None or not _names_value(expression):
        return None
    try:
        value_type = codegen.expression_metal_type(expression)
    except ValueError:
        return None
    if value_type is None:
        return None
    conversion = codegen.metal_lowered_readonly_scalar_conversion(
        value_type, expression
    )
    if conversion is None:
        return None
    name = codegen.sanitize_identifier(codegen.function_output_name(conversion[0]))
    return f"{name}({codegen.generate_expression(expression, is_main)})"


def registered_scalar_fields(structs):
    """Find exact registered representations with one scalar payload.

    Conversion templates for these types are not expanded into helpers. Check
    the complete layout once, before considering any implicit conversions.
    """
    fields = {}
    for name, members in structs.items():
        contract = registered_structure_conversion_for_identity(name)
        if contract is None or not contract.matches_destination_shape(
            tuple(members.items())
        ):
            continue
        sources = [
            field
            for field in contract.fields
            if field.scalar_value is StructureFieldValue.CONVERTED_SOURCE
        ]
        if len(sources) == 1:
            fields[name] = sources[0]
    return fields


def _registered_scalar_field(codegen, value_type):
    if not codegen.registered_scalar_fields:
        return None
    value_type = codegen.metal_source_overload_value_type(value_type)
    if value_type is None or value_type.endswith("*"):
        return None
    name = codegen.normalized_metal_type(codegen.resolve_type_alias(value_type))
    return codegen.registered_scalar_fields.get(name)


def passes_convertible_class(codegen, arguments) -> bool:
    """Whether one of ``arguments`` has a class type with a conversion operator to a scalar."""
    if not codegen.converts_classes and not codegen.registered_scalar_fields:
        return False
    for argument in arguments:
        if not _names_value(argument):
            continue
        try:
            value_type = codegen.expression_metal_type(argument)
        except ValueError:
            continue
        if value_type and (
            codegen.metal_lowered_readonly_scalar_conversions(value_type)
            or _registered_scalar_field(codegen, value_type)
        ):
            return True
    return False


def mark_conversion_operators(functions):
    """Take the marks of the conversion operators off their receivers and note them on the functions."""
    for function in functions:
        parameters = getattr(function, "params", None) or []
        attributes = getattr(parameters[0], "attributes", None) if parameters else None
        names = {getattr(attribute, "name", None) for attribute in attributes or []}
        if names.isdisjoint({DEDUCED_CONVERSION, EXPLICIT_CONVERSION}):
            continue
        parameters[0].attributes = [
            attribute
            for attribute in attributes
            if getattr(attribute, "name", None)
            not in {DEDUCED_CONVERSION, EXPLICIT_CONVERSION}
        ]
        function.is_deduced_conversion = DEDUCED_CONVERSION in names
        function.is_explicit_conversion = EXPLICIT_CONVERSION in names


def _unused_conversions(code, written):
    # Whole identifiers cannot overlap. A qualified spelling can also
    # contain another name, so count those independently as before.
    if len(written) == 1 or not all(re.fullmatch(r"\w+", name) for name in written):
        return [
            name
            for name in written
            if len(re.findall(rf"\b{re.escape(name)}\b", code)) == 1
        ]
    pattern = rf"\b(?:{any_name(written)})\b"
    uses = Counter(match[0] for match in re.finditer(pattern, code))
    return [name for name in written if uses[name] == 1]


def drop_unused_conversions(code, written):
    """``code`` without the functions of ``written``, output name to text, that nothing else in it names."""
    while written:
        unused = _unused_conversions(code, written)
        if not unused:
            break
        for name in unused:
            code = code.replace(written.pop(name), "", 1)
    return code
