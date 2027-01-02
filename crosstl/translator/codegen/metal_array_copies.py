"""Whole-array copies for Metal, whose C arrays are not assignable.

GLSL, HLSL and SPIR-V treat a sized array as a value: ``a = b`` copies every element (GLSL 4.60 section 5.8,
"Assignments"; HLSL arrays assign by value; ``OpStore`` of an array type). The Metal emitter declares arrays with
C syntax, ``float3 a[2]``, and MSL's C++ built-in arrays cannot be assigned or initialized from another array (MSL
specification section 2.1 builds on C++14, [expr.ass]/[dcl.init.aggr]). Both forms used to reach the Metal
compiler and fail there.

:func:`generate_metal_array_copy` writes such an assignment as a loop over the leading extent that assigns one
element at a time. The element assignment goes back through the emitter, so nested arrays become nested loops and
stage-interface members lowered to one field per element are written through their own lowering. The loop
evaluates both sides once per element, so both must be free of effects; any other array copy is refused.

Initializers have the same restriction: neither ``float3 b[2] = a`` nor ``S{a, 1.0}`` can initialize an array
from the array ``a``. :func:`generate_metal_array_initializer` spells such an initializer as the brace list of its
elements, ``{a[0], a[1]}``, which also suits a ``const`` declaration. A stage-interface structure whose array or
matrix member the emitter splits into one field per element or column takes that member's elements as consecutive
initializers instead (:func:`render_metal_split_member_constructor_arguments`).
"""

from __future__ import annotations

import re

from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    AssignmentNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    PrimitiveType,
)
from ..semantics.hub_types import call_name
from ..semantics.rewrite import child_slots, get_child, is_pure
from .array_utils import format_c_style_array_declaration

__all__ = [
    "generate_metal_array_copy",
    "generate_metal_array_initializer",
    "metal_array_extent",
    "render_metal_split_member_constructor_arguments",
]

_ARRAY_TYPE = re.compile(
    r"^(?P<element>.*?)\s*\[\s*(?P<extent>\d+)\s*\](?P<rest>(?:\s*\[\s*\d+\s*\])*)\s*$"
)


def _array_parts(type_name):
    if not isinstance(type_name, str):
        return None
    match = _ARRAY_TYPE.match(type_name)
    if match is None:
        return None
    return match.group("element").strip() + match.group("rest"), int(
        match.group("extent")
    )


def _element(expr, index):
    return ArrayAccessNode(expr, LiteralNode(index, PrimitiveType("int")))


def metal_array_extent(type_name):
    """Leading element count of a C-array type spelling, ``2`` for ``float3[2]``, or ``None`` for other types."""
    if not isinstance(type_name, str):
        return None
    match = _ARRAY_TYPE.match(type_name)
    if match is None:
        return None
    return int(match.group("extent"))


def generate_metal_array_copy(codegen, target, value, *, as_expression=False):
    """Statement lines that copy array ``value`` into array ``target`` element by element, or ``None``.

    ``None`` means ``target`` is not a C array, so ordinary assignment applies.
    """
    target_type = codegen.type_name_string(codegen.expression_result_type(target))
    extent = metal_array_extent(target_type)
    if extent is None:
        return None
    if isinstance(value, ArrayLiteralNode):
        return _generate_metal_array_literal_copy(
            codegen, target, value, target_type, as_expression=as_expression
        )
    if codegen.metal_expression_is_value_array(
        target
    ) and codegen.metal_expression_is_value_array(value):
        # Both are ``array<T, N>`` values, which ordinary assignment copies.
        return None
    prologue = []
    if is_pure(target):
        source = _array_result_source(codegen, value)
        if source is None and not is_pure(value):
            source = _thread_array_source(codegen, value)
        if source is not None:
            prologue.append(source[0])
            value = source[1]
    if not (is_pure(target) and is_pure(value)):
        return codegen.refuse_lowering(
            f"array assignment: '{target_type}' values are copied element by element in Metal, which evaluates "
            "both sides once per element, and this assignment's operands have effects"
        )
    index = _copy_name(codegen, "array_index", target, value)
    element = AssignmentNode(
        ArrayAccessNode(target, IdentifierNode(index)),
        ArrayAccessNode(value, IdentifierNode(index)),
        "=",
    )
    body = codegen.generate_assignment(element)
    return "\n".join(
        [
            *prologue,
            f"for (int {index} = 0; {index} < {extent}; ++{index}) {{",
            str(body),
            "}",
        ]
    )


def _thread_array_source(codegen, value):
    """``(declaration, name)`` binding the thread-storage array ``value`` to a reference, or ``None``.

    The copy loop then reads the reference, so the effects of ``value``, such as the step in ``b[i++]``, happen
    once. Only a row of a local variable's array is bound: it lives in the ``thread`` address space (MSL
    specification section 4.4), and ``auto`` keeps its own type, whether a C array or ``array<T, N>``.
    """
    root = _root_name(value)
    if (
        not isinstance(value, ArrayAccessNode)
        or root is None
        or root not in (getattr(codegen, "local_variable_types", None) or {})
        or codegen.argument_address_space(value) not in (None, "thread")
    ):
        return None
    name = codegen.next_metal_temp_variable("array_source")
    rendered = codegen.generate_expression(value)
    return f"thread auto &{name} = {rendered}", IdentifierNode(name)


def _array_result_source(codegen, value):
    """``(declaration, name)`` holding the ``array<T, N>`` result of a user-function call, or ``None``.

    The copy loop then reads the local, so the call runs once, before the loop changes an array that it reads, as
    in ``a = turn(a)``.
    """
    if not codegen.metal_expression_returns_value_array(value):
        return None
    name = codegen.next_metal_temp_variable("array_result")
    return f"auto {name} = {codegen.generate_expression(value)}", IdentifierNode(name)


def _copy_name(codegen, prefix, target, value):
    """Keep a generated local from hiding either operand of the copy."""
    while True:
        name = codegen.next_metal_temp_variable(prefix)
        if (
            name not in codegen.local_variable_types
            and not _mentions(target, name)
            and not _mentions(value, name)
        ):
            return name


def _list_destination(codegen, target, root, value, bindings):
    """An earlier store must not change where a later one goes, e.g. in a[a[0][0]] = {...}."""
    if isinstance(target, MemberAccessNode):
        owner = _list_destination(codegen, target.object_expr, root, value, bindings)
        return (
            target
            if owner is target.object_expr
            else MemberAccessNode(owner, target.member)
        )
    if isinstance(target, ArrayAccessNode):
        array = _list_destination(codegen, target.array_expr, root, value, bindings)
        index = target.index_expr
        if _mentions(index, root):
            name = _copy_name(codegen, "array_slot", target, value)
            bindings.append(f"auto {name} = {codegen.generate_expression(index)}")
            index = IdentifierNode(name)
        if array is not target.array_expr or index is not target.index_expr:
            return ArrayAccessNode(array, index)
    return target


def _staged_list_copy(codegen, target, value, target_type, bindings):
    """Evaluate every element, including nested rows, before storing through the destination."""
    name = _copy_name(codegen, "array_list", target, value)
    temporary = IdentifierNode(name)
    declaration = format_c_style_array_declaration(codegen.map_type(target_type), name)
    # Nested rows require their array type for the existing element copy loops.
    codegen.local_variable_types[name] = target_type
    try:
        capture = _generate_metal_array_literal_copy(
            codegen, temporary, value, target_type
        )
        stores = generate_metal_array_copy(codegen, target, temporary)
    finally:
        del codegen.local_variable_types[name]
    return "\n".join(("{", *bindings, declaration, capture, stores, "}"))


def _generate_metal_array_literal_copy(
    codegen, target, value, target_type, *, as_expression=False
):
    """Store a brace list in order, zeroing omitted elements as in C++ ([dcl.init.aggr])."""
    element_type, extent = _array_parts(target_type)
    if len(value.elements) > extent:
        return codegen.refuse_lowering(
            f"array assignment: '{target_type}' is assigned a list of {len(value.elements)} elements"
        )
    root = _root_name(target)
    if not (
        root is not None
        and is_pure(target)
        and all(_is_pure_value(codegen, element) for element in value.elements)
    ):
        return codegen.refuse_lowering(
            f"array assignment: '{target_type}' is copied element by element in Metal and this assignment's "
            "operands have effects"
        )
    bindings = []
    target = _list_destination(codegen, target, root, value, bindings)
    if bindings or _mentions(value, root):
        if as_expression:
            return codegen.refuse_lowering(
                "array assignment: copying a list that reads the destination requires a separate statement in Metal"
            )
        return _staged_list_copy(codegen, target, value, target_type, bindings)
    lines = []
    for index, element in enumerate(value.elements):
        assignment = AssignmentNode(_element(target, index), element, "=")
        lines.append(str(codegen.generate_assignment(assignment)))
    for index in range(len(value.elements), extent):
        place = _element(target, index)
        if metal_array_extent(element_type) is not None:
            empty = AssignmentNode(place, ArrayLiteralNode([]), "=")
            lines.append(str(codegen.generate_assignment(empty)))
        else:
            zero = f"{codegen.map_type(element_type)}{{}}"
            lines.append(f"{codegen.generate_expression(place)} = {zero}")
    return "\n".join(lines)


def _root_name(expr):
    """Name of the variable an access path such as ``a.b[i].c`` starts from, or ``None``."""
    while True:
        if isinstance(expr, IdentifierNode):
            return expr.name
        if isinstance(expr, ArrayAccessNode):
            expr = expr.array_expr
        elif isinstance(expr, MemberAccessNode):
            expr = expr.object_expr
        else:
            return None


def _is_pure_value(codegen, expr):
    """:func:`is_pure`, which also admits nested lists and constructors of the program's structures."""
    if isinstance(expr, ArrayLiteralNode):
        return all(_is_pure_value(codegen, element) for element in expr.elements)
    if isinstance(expr, FunctionCallNode) and call_name(expr) in (
        getattr(codegen, "structs_by_name", None) or {}
    ):
        return all(_is_pure_value(codegen, a) for a in expr.arguments or [])
    return is_pure(expr)


def _mentions(node, name):
    if isinstance(node, IdentifierNode):
        return node.name == name
    return any(
        _mentions(get_child(node, field, key), name) for field, key in child_slots(node)
    )


def generate_metal_array_initializer(codegen, expr, field_type, *, value_array=False):
    """Brace list initializing array field ``field_type`` from array value ``expr``, or ``None``.

    ``None`` means the field is not an array or ``expr`` is already an initializer list. ``value_array`` spells the
    list for ``metal::array<T, N>`` instead of a C array (:func:`_value_array_list`).
    """
    parts = _array_parts(codegen.type_name_string(field_type))
    if parts is None or expr is None or isinstance(expr, ArrayLiteralNode):
        return None
    if (
        _array_parts(codegen.type_name_string(codegen.expression_result_type(expr)))
        is None
    ):
        return None
    if not is_pure(expr):
        return codegen.refuse_lowering(
            f"array member initializer: '{codegen.type_name_string(field_type)}' members are initialized element "
            "by element in Metal, which evaluates the array value once per element, and this value has effects"
        )
    elements = _array_elements(codegen, expr, parts, value_array=value_array)
    if value_array and _array_parts(parts[0]) is not None:
        return _value_array_list(elements)
    return "{" + ", ".join(elements) + "}"


def _value_array_list(elements):
    """Fully braced list of one level of a nested ``metal::array``.

    ``metal::array<T, N>`` is a structure whose one member is ``T[N]``, so each level of ``array<array<T, M>, N>``
    takes two braces: with one, the inner lists initialize the outer member's elements and overflow it ("excess
    elements in struct initializer"). A one-level ``array<T, N>`` takes a plain list by brace elision
    ([dcl.init.aggr]/16).
    """
    return "{{" + ", ".join(elements) + "}}"


def generate_metal_value_array_literal(codegen, literal, array_type):
    """Braced list initializing a nested ``array<array<T, M>, N>`` from nested array list ``literal``, or ``None``.

    ``None`` leaves a list without nested lists, which initializes a one-level ``array<T, N>`` as it is.
    """
    if not isinstance(literal, ArrayLiteralNode) or not any(
        isinstance(element, ArrayLiteralNode) for element in literal.elements
    ):
        return None

    def spell(node, type_name):
        parts = _array_parts(type_name)
        if not isinstance(node, ArrayLiteralNode) or parts is None:
            return codegen.generate_expression_with_expected(node, type_name)
        return _value_array_list(
            [spell(element, parts[0]) for element in node.elements]
        )

    return spell(literal, codegen.type_name_string(array_type))


def _array_elements(codegen, expr, parts, *, value_array=False):
    element_type, extent = parts
    rendered = []
    for index in range(extent):
        element = _element(expr, index)
        nested = _array_parts(element_type)
        if nested is not None:
            inner = _array_elements(codegen, element, nested, value_array=value_array)
            if value_array:
                rendered.append(_value_array_list(inner))
            else:
                rendered.append("{" + ", ".join(inner) + "}")
        else:
            rendered.append(
                codegen.generate_expression_with_expected(element, element_type)
            )
    return rendered


def render_metal_split_member_constructor_arguments(codegen, expr, fields, lowerings):
    """Initializers for a structure whose members the emitter split into per-element fields, or ``None``.

    ``fields`` lists the structure's source members as ``(name, type)`` and ``lowerings`` maps a split member to
    its lowering (``kind`` ``"array"`` or ``"matrix"``, with one entry in ``fields`` per emitted field). Returns
    ``None`` when no argument initializes a split member or the call names its arguments, so the ordinary
    rendering applies.
    """
    arguments = list(getattr(expr, "arguments", None) or [])
    if getattr(expr, "named_arguments", None) or len(arguments) != len(fields):
        return None
    if not any(name in lowerings for name, _type in fields):
        return None
    rendered = []
    for (name, field_type), argument in zip(fields, arguments):
        lowering = lowerings.get(name)
        if lowering is None:
            custom = codegen.generate_struct_constructor_argument(argument, field_type)
            rendered.append(
                custom
                if custom is not None
                else codegen.generate_expression_with_expected(argument, field_type)
            )
            continue
        rendered.extend(_split_member_initializers(codegen, name, argument, lowering))
    return rendered


def _split_member_initializers(codegen, name, argument, lowering):
    split_fields = lowering.get("fields") or []
    if lowering.get("kind") == "array" and isinstance(argument, ArrayLiteralNode):
        elements = list(argument.elements or [])
        if len(elements) == 1 and getattr(elements[0], "value", None) in (0, 0.0):
            # ``vec3[2](0)`` is zero in every element.
            elements *= len(split_fields)
        if len(elements) != len(split_fields):
            return [
                codegen.refuse_lowering(
                    f"stage interface member '{name}': {len(elements)} initializers for "
                    f"{len(split_fields)} elements"
                )
            ]
        return [
            codegen.generate_expression_with_expected(element, field_type)
            for element, (_field, field_type) in zip(elements, split_fields)
        ]
    if not is_pure(argument):
        return [
            codegen.refuse_lowering(
                f"stage interface member '{name}': Metal stores each element or column in its own field, so the "
                "initializer is evaluated once per field, and this initializer has effects"
            )
        ]
    return [
        codegen.generate_expression_with_expected(_element(argument, index), field_type)
        for index, (_field, field_type) in enumerate(split_fields)
    ]
