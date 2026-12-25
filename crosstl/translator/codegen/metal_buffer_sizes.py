"""``length()`` of a storage block's runtime array in Metal output, from a buffer that holds the block's size.

GLSL answers ``block.items.length()`` from the size of the bound buffer (GLSL 4.60 section 4.1.9). A Metal buffer
argument is a pointer (Metal Shading Language Specification section 2.8), which carries no size, so the host has to
pass it. :func:`declare_metal_buffer_sizes` declares one constant buffer for each block whose length the program
reads::

    constant uint* itemsSize [[buffer(3)]]

``itemsSize[0]`` is the number of bytes the buffer of ``items`` holds from the bound offset on; for an array of blocks,
``itemsSize[i]`` is that of ``items[i]``. The generator computes ``int((itemsSize[0] - offset) / stride)`` from it, with
the offset and stride of the block's std430 or std140 layout. The buffer is an ordinary module resource, so helper
functions receive it and it takes a free buffer index.

The output's first lines name these buffers in a ``// crosstl-buffer-sizes:`` record, and with them the ``<name>Length``
buffers that answer ``GetDimensions`` of a structured buffer, which hold a number of elements. The project's reflection
reads the record (:mod:`crosstl.translator.buffer_sizes`).
"""

from __future__ import annotations

from .. import ast as A
from ..artifact_contracts import with_artifact_contract_header
from ..buffer_sizes import buffer_size_header
from ..semantics.hub_types import iter_functions, iter_structs
from ..semantics.storage_blocks import _declared_names, _ends_in_runtime_array, _walk

__all__ = ["declare_metal_buffer_sizes", "with_metal_buffer_sizes"]

BLOCK_ATTRIBUTE = "glsl_buffer_block"
SIZE_ATTRIBUTE = "buffer_size_of"


def declare_metal_buffer_sizes(program):
    """Declare a size buffer for each block of ``program`` whose runtime array's ``length()`` is read."""
    structs = {
        struct.name: struct
        for struct in iter_structs(program)
        if _ends_in_runtime_array(struct)
    }
    blocks = {
        variable.name: variable
        for variable in getattr(program, "global_variables", None) or []
        if _is_runtime_block(variable, structs)
    }
    if not blocks:
        return program
    # A function's own variable of the same name is another variable.
    for name in _declared_names(program):
        blocks.pop(name, None)
    sizes = {}
    taken = None
    for function in iter_functions(program):
        for node in _walk(function.body):
            block, index = _length_of(node, blocks, structs)
            if block is None:
                continue
            if taken is None:
                taken = _names(program)
            if block not in sizes:
                sizes[block] = _fresh(f"{block}Size", taken)
            node.arguments = node.args = [
                A.ArrayAccessNode(
                    A.IdentifierNode(sizes[block]),
                    (
                        A.LiteralNode(0, A.PrimitiveType("int"))
                        if index is None
                        else index
                    ),
                )
            ]
    for block, name in sizes.items():
        program.global_variables.append(
            A.VariableNode(
                name,
                A.NamedType("StructuredBuffer", [A.PrimitiveType("uint")]),
                attributes=[
                    A.AttributeNode("constant", []),
                    A.AttributeNode(SIZE_ATTRIBUTE, [A.IdentifierNode(block)]),
                ],
            )
        )
    return program


def with_metal_buffer_sizes(code, generator, program):
    """``code`` with the record that names its size and length buffers, or unchanged when it has none."""
    records = {}
    for variable in getattr(program, "global_variables", None) or []:
        for attribute in getattr(variable, "attributes", None) or []:
            if attribute.name == SIZE_ATTRIBUTE:
                records[variable.name] = {
                    "buffer": attribute.arguments[0].name,
                    "unit": "bytes",
                }
    for (
        variable,
        _binding,
        _type,
        _size,
    ) in generator.structured_buffer_length_variables:
        name = generator.structured_buffer_length_resource_name(variable.name)
        records[name] = {"buffer": variable.name, "unit": "elements"}
    if not records:
        return code
    return with_artifact_contract_header(code, buffer_size_header(records))


def _block_struct(variable):
    declared = getattr(variable, "var_type", None)
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return getattr(declared, "name", None)


def _is_runtime_block(variable, structs):
    return _block_struct(variable) in structs and any(
        attribute.name == BLOCK_ATTRIBUTE
        for attribute in getattr(variable, "attributes", None) or []
    )


def _length_of(node, blocks, structs):
    """The block and array index of ``block[index].items.length()`` with ``items`` its runtime array."""
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return None, None
    member = node.function
    if not (isinstance(member, A.MemberAccessNode) and member.member == "length"):
        return None, None
    array = member.object_expr
    if not isinstance(array, A.MemberAccessNode):
        return None, None
    owner, index = array.object_expr, None
    if isinstance(owner, A.ArrayAccessNode):
        owner, index = owner.array_expr, owner.index_expr
    variable = blocks.get(getattr(owner, "name", None))
    if variable is None or not isinstance(owner, A.IdentifierNode):
        return None, None
    if structs[_block_struct(variable)].members[-1].name != array.member:
        return None, None
    return variable.name, index


def _names(program):
    names = {getattr(v, "name", None) for v in program.global_variables or []}
    names.update(struct.name for struct in iter_structs(program))
    for function in iter_functions(program):
        names.add(function.name)
        names.update(getattr(p, "name", None) for p in function.parameters or [])
        names.update(
            n.name
            for n in _walk(function.body)
            if isinstance(n, (A.VariableNode, A.IdentifierNode))
        )
    return names


def _fresh(preferred, taken):
    name, number = preferred, 0
    while name in taken:
        number += 1
        name = f"{preferred}{number}"
    taken.add(name)
    return name
