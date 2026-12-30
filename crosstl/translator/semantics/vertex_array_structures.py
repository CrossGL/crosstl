"""Geometry and tessellation shaders whose vertices hold structures, for targets that take no such nesting.

:mod:`.nested_stage_interfaces` gives the vertex shader before one of HLSL's geometry, hull and domain shaders, and the
fragment shader after it, a structure with one member per innermost member. The stages between them have to receive and
write the same ones, which are elements of arrays, patches and streams here::

    void main(triangle VsOut input[3], inout TriangleStream<GsOut> stream) {
        GsOut v; v.a = input[0].a; stream.Append(v);
    }

:func:`separate_stream_structures` changes the element types of a geometry shader's streams, in the functions that take
a stream too, and ``Append`` copies its vertex into the flat structure. :func:`separate_array_structures` does so for the
input primitive and for an ``InputPatch`` or ``OutputPatch``: ``input[i].a.uv`` reads the flat member ``input[i].uv``, and
an input that is used in any other way is copied into an array of the declared structure first.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import clone, set_child
from .stage_varyings import literal_int, replace_statement, slots

__all__ = ["separate_array_structures", "separate_stream_structures"]

_STREAMS = frozenset({"PointStream", "LineStream", "TriangleStream"})
_PATCHES = frozenset({"InputPatch", "OutputPatch"})
_TOPOLOGIES = frozenset({"point", "line", "lineadj", "triangle", "triangleadj"})


def separate_stream_structures(function, structs, interfaces, unique, copies) -> None:
    """Give the streams that ``function`` takes the structures of ``interfaces``.

    ``unique(name)`` makes a name for a local of ``function``, and ``copies`` the assignments between a declared structure
    and its flat one.
    """
    for parameter in function.parameters or []:
        arguments = getattr(parameter.param_type, "generic_args", None) or []
        if (
            getattr(parameter.param_type, "name", None) not in _STREAMS
            or len(arguments) != 1
        ):
            continue
        struct = interfaces.nested(arguments[0], structs)
        if struct is None:
            continue
        flat, places = interfaces.flat_struct(struct, structs)
        parameter.param_type = clone(parameter.param_type)
        parameter.param_type.generic_args = [A.NamedType(flat)]
        _append_flat_vertices(
            function,
            parameter.name,
            struct.name,
            flat,
            lambda source, target, places=places: copies(
                source, target, places, inward=False
            ),
            unique,
        )


def separate_array_structures(function, structs, interfaces, unique, copies) -> None:
    """Give the primitive or patches that the stage function ``function`` takes the structures of ``interfaces``."""
    for parameter in function.parameters or []:
        element, count = _vertex_array(parameter)
        struct = interfaces.nested(element, structs) if count else None
        if struct is None:
            continue
        flat, places = interfaces.flat_struct(struct, structs)
        name = parameter.name
        if not _read_flat_members(
            function, name, {place: member for member, place, _count in places}
        ):
            parameter.name = unique(f"{name}_interface")
            elements = [
                ((index, member), (index, *place), size)
                for index in range(count)
                for member, place, size in places
            ]
            size = A.LiteralNode(count, A.PrimitiveType("int"))
            function.body.statements[:0] = [
                A.VariableNode(name, A.ArrayType(clone(element), size)),
                *copies(name, parameter.name, elements, inward=True),
            ]
        parameter.param_type = clone(parameter.param_type)
        if isinstance(parameter.param_type, A.ArrayType):
            parameter.param_type.element_type = A.NamedType(flat)
        else:
            parameter.param_type.generic_args[0] = A.NamedType(flat)


def _vertex_array(parameter):
    """The element type and the number of the vertices in a primitive or a patch, or ``(None, None)``."""
    kind = parameter.param_type
    arguments = getattr(kind, "generic_args", None) or []
    if isinstance(kind, A.ArrayType):
        qualifiers = {str(name).lower() for name in parameter.qualifiers or []}
        if qualifiers & _TOPOLOGIES:
            return kind.element_type, literal_int(kind.size)
    elif getattr(kind, "name", None) in _PATCHES and len(arguments) == 2:
        return arguments[0], literal_int(arguments[1])
    return None, None


def _append_flat_vertices(function, stream, declared, flat, copies, unique):
    """Copy what ``function`` appends to ``stream`` into the structure ``flat``."""
    appended = [
        node
        for *_slot, node in slots(function.body)
        if isinstance(node, A.ExpressionStatementNode)
        and isinstance(node.expression, A.FunctionCallNode)
        and isinstance(node.expression.function, A.MemberAccessNode)
        and node.expression.function.member == "Append"
        and getattr(node.expression.function.object_expr, "name", None) == stream
        and len(node.expression.arguments or []) == 1
    ]
    if not appended:
        return
    result = unique("stream_vertex")
    for statement in appended:
        call = statement.expression
        value, before = call.arguments[0], []
        if not isinstance(value, A.IdentifierNode):
            source = unique("stage_value")
            before.append(A.VariableNode(source, A.NamedType(declared), value))
            value = A.IdentifierNode(source)
        call.arguments = [A.IdentifierNode(result)]
        if hasattr(call, "args"):
            call.args = call.arguments
        replacement = [
            *before,
            A.VariableNode(result, A.NamedType(flat)),
            *copies(value.name, result),
            A.ExpressionStatementNode(call),
        ]
        replace_statement(function.body, statement, [A.BlockNode(replacement)])


def _read_flat_members(function, name, flat):
    """Name the members of ``flat`` in the reads of ``name[i]``, if every use of the array reads one of them."""
    chains, uses = [], 0
    for parent, field, key, node in slots(function.body):
        if isinstance(node, A.IdentifierNode) and node.name == name:
            uses += 1
        place, base = _member_path(node)
        if place in flat and _is_element(base, name):
            chains.append((parent, field, key, base, flat[place]))
        if isinstance(node, A.VariableNode) and node.name == name:
            return False
    if uses != len(chains):
        return False
    for parent, field, key, base, member in chains:
        set_child(parent, field, key, A.MemberAccessNode(base, member))
    return True


def _is_element(node, name):
    return (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and node.array_expr.name == name
    )


def _member_path(node):
    """The members and constant indices that ``node`` reads of ``array[i]``, and that element."""
    path = []
    while True:
        if isinstance(node, A.MemberAccessNode):
            path.append(node.member)
            node = node.object_expr
        elif (
            path
            and isinstance(node, A.ArrayAccessNode)
            and not isinstance(node.array_expr, A.IdentifierNode)
            and literal_int(node.index_expr) is not None
        ):
            path.append(literal_int(node.index_expr))
            node = node.array_expr
        else:
            return tuple(reversed(path)), node
