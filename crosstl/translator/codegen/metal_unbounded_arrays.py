"""Argument buffers for unbounded sampler and buffer arrays and samplers that exceed the Metal argument table.

A Metal entry point binds a fixed number of samplers and buffers. The generator therefore gives an unsized
``SamplerState s[]`` or ``StructuredBuffer<T> b[]`` the length that its indices need, and
:class:`.resource_array_bounds.ResourceArrayIndexUnboundedError` stops it at an index without a bound. The host then
decides the length, which Metal expresses with a buffer of structures that each hold one resource (MSL specification,
"Argument Buffers"), as :mod:`.metal_runtime_texture_arrays` writes texture arrays. The generator renders the program
again with such an array lowered here:

.. code-block:: metal

    struct s_slot { sampler sampler_state; };
    struct b_slot { const device T* elements; };
    ... const device s_slot* s [[buffer(1)]], const device b_slot* b [[buffer(2)]] ...
    ... tex.sample(s[i].sampler_state, uv) + b[i].elements[k]

* ``b[i][k]`` and ``buffer_load(b[i], k)`` read ``b[i].elements[k]``.
* A GLSL block array (``buffer Block { ... } b[];``) has one structure per buffer: ``b[i].member`` becomes
  ``b[i].elements[0].member``. A block with a member of unknown length keeps the refusal.
* A buffer array keeps its binding. A sampler array takes a free buffer slot, since its own binding is a sampler slot.

An array used in another way, such as one passed whole to a function, a length query or a ``coherent`` buffer, keeps
the refusal.
"""

from __future__ import annotations

from copy import deepcopy

from ..ast import (
    ArrayAccessNode,
    ArrayType,
    AttributeNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    NamedType,
    PointerType,
    PrimitiveType,
    StructMemberNode,
    StructNode,
    VariableNode,
)
from ..semantics.constant_buffers import (
    is_constant_buffer_array,
    lower_constant_buffer_resources,
)
from ..semantics.resource_shadows import rename_shadows
from ..semantics.rewrite import child_slots, get_child, set_child
from .glsl_block_layout import (
    BUFFER_LAYOUT_ATTRIBUTE,
    GLSL_BLOCK_LAYOUTS,
    STD430_LAYOUT,
)
from .metal_runtime_texture_arrays import (
    SAMPLER_MEMBER,
    called_name,
    function_declared_names,
    is_sampler_type,
    program_functions,
    program_stages,
    slot_name,
    taken_type_names,
    walk_nodes,
)

__all__ = [
    "BLOCK_ELEMENT",
    "BUFFER_ELEMENT",
    "BUFFER_MEMBER",
    "lower_metal_constant_buffers",
    "lower_unbounded_resource_arrays",
]

BUFFER_MEMBER = "elements"
# The annotations that name what each buffer of an argument buffer holds: one block, or elements of a type.
BLOCK_ELEMENT = "metal.block_array_element"
BUFFER_ELEMENT = "metal.buffer_array_element"

_READ_ONLY = "StructuredBuffer"
_BUFFERS = frozenset({_READ_ONLY, "RWStructuredBuffer"})
_BLOCK_ATTRIBUTE = "glsl_buffer_block"


class _Array:
    """How one array is declared and read: ``kind`` is ``sampler``, ``buffer`` or ``block``.

    ``layout`` is the one that a GLSL block array declares.
    """

    def __init__(self, kind, member_type=None, read_only=True, layout=None):
        self.kind = kind
        self.member_type = member_type
        self.read_only = read_only
        self.layout = layout

    def slot(self, name):
        if self.kind == "sampler":
            member = StructMemberNode(SAMPLER_MEMBER, PrimitiveType("sampler"))
        else:
            pointer = PointerType(
                deepcopy(self.member_type),
                is_mutable=not self.read_only,
                address_space="device",
            )
            spaces = ["const", "device"] if self.read_only else ["device"]
            member = StructMemberNode(
                BUFFER_MEMBER,
                pointer,
                attributes=[AttributeNode(space) for space in spaces],
            )
        return StructNode(name, [member])


def _attributes(variable):
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(variable, "attributes", None) or []
    }


def _block_layout(variable):
    """The layout in ``@glsl_buffer_block(scalar)``; a storage block that names none has std430."""
    for attribute in variable.attributes:
        if str(attribute.name).lower() == _BLOCK_ATTRIBUTE and attribute.arguments:
            argument = attribute.arguments[0]
            return str(getattr(argument, "name", getattr(argument, "value", argument)))
    return STD430_LAYOUT


def _array(variable, structs):
    """The :class:`_Array` of an array declaration, or ``None`` for one that stays refused."""
    var_type = getattr(variable, "var_type", None)
    if not isinstance(var_type, ArrayType):
        return None
    element = var_type.element_type
    if isinstance(element, ArrayType):
        return None
    if is_sampler_type(element):
        return _Array("sampler")
    if var_type.size is not None:
        return None
    qualifiers = {
        str(value).lower() for value in getattr(variable, "qualifiers", None) or []
    }
    if getattr(variable, "resource_qualifiers", None) or qualifiers & {
        "coherent",
        "volatile",
    }:
        return None
    name = str(getattr(element, "name", "") or "")
    arguments = list(getattr(element, "generic_args", None) or [])
    if name in _BUFFERS and len(arguments) == 1:
        return _Array("buffer", arguments[0], name == _READ_ONLY)
    if _BLOCK_ATTRIBUTE in _attributes(variable) and name in structs:
        if any(
            isinstance(member.member_type, ArrayType)
            and member.member_type.size is None
            for member in structs[name].members
        ):
            return None
        layout = _block_layout(variable)
        if layout not in GLSL_BLOCK_LAYOUTS:
            return None
        return _Array("block", element, "readonly" in qualifiers, layout)
    return None


def _holders(program):
    yield program, "global_variables"
    for stage in program_stages(program):
        yield stage, "local_variables"


def _declared(program, names):
    structs = {
        struct.name: struct
        for holder, field in [
            (program, "structs"),
            *((stage, "local_structs") for stage in program_stages(program)),
        ]
        for struct in getattr(holder, field, None) or []
        if isinstance(struct, StructNode)
    }
    found, counts = {}, {}
    for holder, field in _holders(program):
        for variable in getattr(holder, field, None) or []:
            name = getattr(variable, "name", None)
            if name not in names or not isinstance(variable, VariableNode):
                continue
            counts[name] = counts.get(name, 0) + 1
            if is_constant_buffer_array(variable):
                element = variable.var_type.element_type
                if getattr(element, "name", None) in structs:
                    found[name] = _Array("block", element)
            else:
                found[name] = _array(variable, structs)
    return {
        name: array
        for name, array in found.items()
        if array is not None and counts[name] == 1
    }


def _uses(functions, arrays):
    """``(array name, parent, field, key)`` of each element access, and the arrays with any other use."""
    uses, elements, references = [], {}, {}
    for function in functions:
        for parent in walk_nodes(function, set()):
            if isinstance(parent, IdentifierNode) and parent.name in arrays:
                references[parent.name] = references.get(parent.name, 0) + 1
            for field, key in list(child_slots(parent)):
                child = get_child(parent, field, key)
                if not isinstance(child, ArrayAccessNode) or not isinstance(
                    child.array_expr, IdentifierNode
                ):
                    continue
                name = child.array_expr.name
                array = arrays.get(name)
                if array is not None and _supported(array, parent, child):
                    elements.setdefault(name, set()).add(id(child))
                    uses.append((name, parent, field, key))
    rejected = {
        name
        for name in arrays
        if not elements.get(name) or len(elements[name]) != references.get(name)
    }
    return uses, rejected


def _supported(array, parent, access):
    if array.kind == "sampler":
        return isinstance(parent, FunctionCallNode)
    if array.kind == "block":
        return isinstance(parent, MemberAccessNode)
    if isinstance(parent, ArrayAccessNode):
        return parent.array_expr is access
    return _is_load(parent) and parent.arguments[0] is access


def _is_load(node):
    return (
        isinstance(node, FunctionCallNode)
        and called_name(node) == "buffer_load"
        and len(node.arguments or []) == 2
    )


def _rewrite(array, parent, field, key):
    access = get_child(parent, field, key)
    if array.kind == "sampler":
        set_child(parent, field, key, MemberAccessNode(access, SAMPLER_MEMBER))
        return
    elements = MemberAccessNode(access, BUFFER_MEMBER)
    if array.kind == "block":
        elements = ArrayAccessNode(elements, LiteralNode(0, PrimitiveType("int")))
    set_child(parent, field, key, elements)


def _index_loads(node, arrays):
    """Write ``buffer_load(b[i], k)`` as ``b[i][k]`` for each array in ``arrays``."""
    for parent in list(walk_nodes(node, set())):
        for field, key in list(child_slots(parent)):
            child = get_child(parent, field, key)
            if not _is_load(child):
                continue
            element, index = child.arguments
            if (
                isinstance(element, ArrayAccessNode)
                and isinstance(element.array_expr, IdentifierNode)
                and element.array_expr.name in arrays
            ):
                set_child(parent, field, key, ArrayAccessNode(element, index))


def _declaration(variable, array, slot):
    attributes = [
        deepcopy(attribute)
        for attribute in getattr(variable, "attributes", None) or []
        if array.kind != "sampler"
        and str(getattr(attribute, "name", "")).lower() != _BLOCK_ATTRIBUTE
    ]
    # A store through a member of a read-only structure is one to a read-only resource for the generator.
    kind = _READ_ONLY if array.read_only else "RWStructuredBuffer"
    buffer = NamedType(kind, [NamedType(slot)])
    result = VariableNode(variable.name, buffer, attributes=attributes)
    if is_constant_buffer_array(variable) or array.kind == "block":
        # The source layout describes the block behind the pointer, not the argument buffer slot.
        result.add_annotation(BLOCK_ELEMENT, deepcopy(array.member_type))
        if array.layout is not None:
            result.attributes.append(
                AttributeNode(BUFFER_LAYOUT_ATTRIBUTE, [IdentifierNode(array.layout)])
            )
    elif array.kind == "buffer":
        # So does the layout of a structured buffer: it places the elements that each slot points to.
        result.add_annotation(BUFFER_ELEMENT, deepcopy(array.member_type))
    return result


def lower_unbounded_resource_arrays(ast, names):
    """``ast``, or a copy in which each sampler and buffer array in ``names`` is an argument buffer."""
    if not names or not hasattr(ast, "global_variables"):
        return ast
    # The texture pass may already have handled every name.
    arrays = _declared(ast, names)
    if not arrays:
        return ast
    ast = deepcopy(ast)
    functions = program_functions(ast)
    shadowed = function_declared_names(functions).intersection(arrays)
    if shadowed:
        # Resolve locals before counting accesses by name. Entry parameters and
        # resource arguments keep their names and can still block the rewrite.
        rename_shadows(ast, shadowed)
        shadowed = function_declared_names(functions)
        arrays = {name: array for name, array in arrays.items() if name not in shadowed}
    _, rejected = _uses(functions, arrays)
    arrays = {name: arrays[name] for name in sorted(arrays) if name not in rejected}
    if not arrays:
        return ast
    for function in functions:
        _index_loads(function, arrays)
    uses, _ = _uses(functions, arrays)
    for name, parent, field, key in uses:
        _rewrite(arrays[name], parent, field, key)
    taken = taken_type_names(ast)
    slots = {name: slot_name(name, taken) for name in arrays}
    ast.structs = [
        *(getattr(ast, "structs", None) or []),
        *(arrays[name].slot(slots[name]) for name in arrays),
    ]
    for holder, field in _holders(ast):
        variables = getattr(holder, field, None) or []
        for index, variable in enumerate(variables):
            if getattr(variable, "name", None) in arrays:
                variables[index] = _declaration(
                    variable, arrays[variable.name], slots[variable.name]
                )
    return ast


def _constant_array_names(ast):
    return {
        node.name
        for holder, field in _holders(ast)
        for node in getattr(holder, field, None) or []
        if is_constant_buffer_array(node)
    }


def lower_metal_constant_buffers(ast, refuse):
    """Bind each array of constant buffers through one argument buffer of read-only block pointers.

    Each indexed block can reside in its own allocation, even for a fixed-size array. The host encodes the
    pointer to each block at the corresponding slot. An ordinary uniform array still occupies a single buffer.
    """
    lowered = lower_constant_buffer_resources(
        ast,
        lambda name: refuse(
            f"array of constant buffers '{name}': use a one-dimensional descriptor array for Metal"
        ),
        block_arrays=True,
    )
    if lowered is ast:
        return ast
    names = _constant_array_names(lowered)
    if not names:
        return lowered
    ast = lower_unbounded_resource_arrays(lowered, names)
    for name in sorted(_constant_array_names(ast)):
        refuse(
            f"array of constant buffers '{name}': use a distinct name and read struct members through "
            "an indexed block to bind a Metal argument buffer"
        )
    return ast
