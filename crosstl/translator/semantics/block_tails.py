"""Storage blocks that hold members before a runtime array, in Rust and Mojo output: two buffers at one binding.

GLSL 4.60 section 4.3.9 lets the last member of a storage block be an array without a size, behind other members:
``buffer C { uint count; vec4 items[]; } c;``. A rust-gpu entry point binds a storage buffer as a reference to a sized
structure or as a slice, and neither is both. Vulkan lets two variables of one shader have the same binding (Vulkan 1.3
section 15.5.3), so :func:`split_block_tails` declares the members before the array as one block and the array as
another one at the same binding. The second starts at the first byte of the buffer, so ``c.items[i]`` becomes
``c_items.items[i + k]`` for an array that starts ``k`` elements into the block, and its length is ``k`` smaller. A Mojo kernel receives a buffer as a pointer, so its host passes
the address of the buffer for both.

A block whose array does not start at a multiple of its stride keeps its form, which the generator refuses, and so does
one whose array the program uses other than by element or length. A block of which only the array is used is that array.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from ..codegen.glsl_block_layout import (
    STD140_LAYOUT,
    STD430_LAYOUT,
    HlslLayoutError,
    block_array_stride,
    block_size,
    block_struct_placements,
    crossgl_struct_layout_type,
)
from .block_buffers import _BLOCK, _array_use, _is_std430_block
from .hub_types import iter_functions, iter_structs
from .member_placements import _sized, _Structs
from .static_locals import _declared_names, _fresh_name
from .storage_blocks import _ends_in_runtime_array, _parents, _replace, _walk

__all__ = ["block_of_tail", "settle_std140_blocks", "split_block_tails"]

TARGETS = frozenset({"mojo", "rust", "webgl"})
_TAIL = "tail_of_block"


def block_of_tail(variable):
    """The name of the block whose runtime array ``variable`` holds, or ``None``."""
    for attribute in getattr(variable, "attributes", None) or []:
        if attribute.name == _TAIL:
            return attribute.arguments[0].name
    return None


def split_block_tails(program, target) -> int:
    """Declare the runtime array of each mixed storage block as a block of its own; returns how many."""
    if str(target or "") not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    structs = {struct.name: struct for struct in iter_structs(program)}
    split = 0
    for variable in list(program.global_variables or []):
        if not _is_std430_block(variable, structs):
            continue
        struct = structs[variable.var_type.name]
        if len(struct.members) < 2 or not _ends_in_runtime_array(struct):
            continue
        if str(target) == "rust" and not any(
            attribute.name == "binding" for attribute in variable.attributes
        ):
            # The generator assigns the bindings of other blocks, one for each variable.
            continue
        first = _first_element(program, struct)
        uses = _tail_uses(program, variable.name, struct.members[-1].name)
        if first is not None and uses is not None:
            _split(program, variable, struct, first, *uses)
            split += 1
    return split


def _layout_type(program, struct):
    """The layout of the block ``struct``, a runtime array of which counts as one element."""
    layouts = _Structs(program)
    members = [
        (item[0], _sized(item[1]), *item[2:])
        for item in layouts.tuples(struct.members, True)
    ]
    return crossgl_struct_layout_type(
        struct.name,
        members,
        lambda name: layouts.members(name, True),
        (struct.name,),
    )


def _layouts_agree(layout_type):
    """Whether std140 and std430 place every scalar in ``layout_type`` at the same byte."""
    kind = layout_type.kind
    if kind == "struct":
        std140, std430 = (
            block_struct_placements(layout_type, layout)
            for layout in (STD140_LAYOUT, STD430_LAYOUT)
        )
        return (
            std140[1] == std430[1]
            and all(a.offset == b.offset for a, b in zip(std140[0], std430[0]))
            and all(_layouts_agree(member) for _name, member in layout_type.members)
        )
    if kind == "array":
        return block_array_stride(layout_type, STD140_LAYOUT) == block_array_stride(
            layout_type, STD430_LAYOUT
        ) and _layouts_agree(layout_type.element)
    return block_size(layout_type, STD140_LAYOUT) == block_size(
        layout_type, STD430_LAYOUT
    )


def settle_std140_blocks(program, target) -> None:
    """Mark the std140 storage blocks that std430 lays out in the same way as std430 blocks, which more passes take."""
    if target != "webgl" or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    for variable in program.global_variables or []:
        block = next((a for a in variable.attributes or [] if a.name == _BLOCK), None)
        named = [getattr(a, "name", None) for a in getattr(block, "arguments", [])]
        struct = structs.get(getattr(variable.var_type, "name", None))
        if named != [STD140_LAYOUT] or struct is None:
            continue
        try:
            if _layouts_agree(_layout_type(program, struct)):
                block.arguments = [A.IdentifierNode(STD430_LAYOUT)]
        except HlslLayoutError:
            continue


def _first_element(program, struct):
    """How many elements of the runtime array would fit before it, or ``None`` when no whole number would."""
    try:
        layout_type = _layout_type(program, struct)
        placements, _size = block_struct_placements(
            layout_type, STD430_LAYOUT, root=True
        )
        tail = placements[-1]
        first, rest = divmod(
            tail.offset, block_array_stride(tail.layout_type, STD430_LAYOUT)
        )
    except HlslLayoutError:
        return None
    return None if rest else first


def _tail_uses(program, block, member):
    """``(uses, parents, other)`` of the array ``member`` of ``block``, or ``None`` when one is not an element or length.

    ``other`` says whether the program uses another member of the block.
    """
    parents = _parents(program)
    uses, other = [], False
    for function in iter_functions(program):
        if any(getattr(p, "name", None) == block for p in function.parameters or []):
            continue
        for node in _walk(function.body):
            if isinstance(node, A.VariableNode) and node.name == block:
                return None
            if not (isinstance(node, A.IdentifierNode) and node.name == block):
                continue
            access = parents.get(id(node), (None, None, None))[0]
            if not isinstance(access, A.MemberAccessNode):
                return None
            if access.member == member:
                use = _array_use(node, member, parents)
                if use is None:
                    return None
                uses.append((node, use))
            else:
                other = True
    return uses, parents, other


def _split(program, variable, struct, first, uses, parents, other):
    taken = _declared_names(program) | {s.name for s in iter_structs(program)}
    tail = struct.members.pop()
    held = deepcopy(struct)
    held.name = _fresh_name(f"{struct.name}_{tail.name}", taken)
    held.members = [tail]
    tail.attributes = [
        attribute
        for attribute in tail.attributes or []
        if attribute.name not in ("offset", "align")
    ]
    block = deepcopy(variable)
    block.name = _fresh_name(f"{variable.name}_{tail.name}", taken)
    block.var_type = block.vtype = A.NamedType(held.name)
    program.structs.insert(program.structs.index(struct) + 1, held)
    place = program.global_variables.index(variable)
    if other or not uses:
        block.attributes.append(
            A.AttributeNode(_TAIL, [A.IdentifierNode(variable.name)])
        )
        program.global_variables.insert(place + 1, block)
    else:
        program.global_variables[place] = block
    for node, use in uses:
        node.name = block.name
        if not first:
            continue
        count = A.LiteralNode(first, A.PrimitiveType("int"))
        if isinstance(use, A.ArrayAccessNode):
            use.index_expr = A.BinaryOpNode(use.index_expr, "+", count)
        else:
            length = deepcopy(use)
            _replace(parents, use, A.BinaryOpNode(length, "-", count))
