"""Storage blocks with scalar or std140 layout, on targets without such a layout: a buffer of 32-bit words.

GLSL's ``layout(std140) buffer`` puts array elements and matrix columns 16 bytes apart, and GL_EXT_scalar_block_layout's
``layout(scalar) buffer`` aligns every vector to its scalar (GLSL 4.60 section 7.6.2.2; Vulkan specification, "Offset
and Stride Assignment"). WGSL lays out its storage buffers by rules of its own, which are std430's for these types, and
Metal has the scalar layout only for packed types.

:func:`lay_out_blocks_in_words` declares such a block as ``RWStructuredBuffer<uint>`` and rewrites every access to its
members with the word offsets of its layout, by the rewriter of :mod:`.structured_layouts`. The block's last member may
be a runtime array; its length is the number of its strides after its offset. A block that std430 lays out the same way
becomes a std430 block instead. A block this pass cannot split into words, such as one with 64-bit members, or an array
of blocks keeps its form, which the generators refuse.
"""

from __future__ import annotations

from dataclasses import replace

from .. import ast as A
from ..codegen.buffer_member_layout import member_explicit_offset, member_is_row_major
from .hub_types import iter_functions, iter_structs
from .lane_atomics import lane_atomic_elements
from .rewrite import child_slots, get_child, set_child
from .storage_blocks import StorageBlockNormalizer, _declared_names
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    _Buffer,
    _layout,
    _literal,
    _product,
    _Rewriter,
    _round,
    _Shape,
    _Shapes,
    _sum,
    _uint,
    rewrite_buffers,
)

__all__ = ["lay_out_blocks_in_words"]

# The block layouts that each target has no declaration for.
_TARGETS = {
    "wgsl": frozenset({"scalar", "std140"}),
    "webgpu": frozenset({"scalar", "std140"}),
    "metal": frozenset({"scalar"}),
}
_ATTRIBUTE = "glsl_buffer_block"


class _BlockShapes(_Shapes):
    """The shapes of the members of blocks under one block layout."""

    def __init__(self, program, layout):
        # The scalar layout is that of an HLSL structured buffer.
        super().__init__(program, "hlsl" if layout == "scalar" else "std430")
        self.spacing = 16 if layout == "std140" else 1

    def of(self, type_node, context):
        shape = super().of(type_node, context)
        if self.spacing == 1:
            return shape
        if shape.form == "array":
            element = replace(shape.element, spacing=self.spacing)
            return replace(shape, element=element, spacing=self.spacing)
        if shape.form in ("matrix", "struct"):
            return replace(shape, spacing=self.spacing)
        return shape

    def block(self, struct):
        """The shape of the block ``struct``; a runtime array at its end counts as one element."""
        members, offset = [], 0
        for member in struct.members:
            context = f"storage block {struct.name}, member {member.name}"
            member_type = member.member_type
            if isinstance(member_type, A.ArrayType) and member_type.size is None:
                one = A.LiteralNode(1, A.PrimitiveType("int"))
                member_type = A.ArrayType(member_type.element_type, one)
            shape = self.of(member_type, context)
            if member_is_row_major(member):
                shape = self.row_major(shape)
            size, alignment, _leaves = _layout(shape, self.source)
            placed = member_explicit_offset(member)
            offset = _round(offset, alignment) if placed is None else placed
            members.append((member.name, shape, offset // self.unit))
            offset += size
        return _Shape(
            "struct",
            name=struct.name,
            members=tuple(members),
            source=self.source,
            spacing=self.spacing,
        )


class _BlockLengths:
    """Counts the elements of the runtime array at the end of a block, which is the only element of its buffer.

    A subclass has ``length(words, place)``: how many elements of the array at ``place`` are in ``words`` words.
    """

    def dimension_method(self, node, arguments):
        callee = node.name
        if not (
            isinstance(callee, A.MemberAccessNode)
            and callee.member == "length"
            and not arguments
        ):
            return super().dimension_method(node, arguments)
        place = self.access(callee.object_expr)
        if place is None or place.shape.form != "array":
            return super().dimension_method(node, arguments)
        last = place.buffer.shape.members[-1]
        if place.shape is not last[1] or last[0] not in place.buffer.runtime:
            return A.LiteralNode(place.shape.count, A.PrimitiveType("int"))
        words = _uint(
            A.FunctionCallNode(
                A.IdentifierNode("buffer_dimensions"),
                [self.buffer_reference(place)],
            )
        )
        return A.FunctionCallNode(A.IdentifierNode("int"), [self.length(words, place)])


class _BlockRewriter(_BlockLengths, _Rewriter):
    """Rewrites ``v[0].m`` of a block ``v`` as words of the buffer ``v``."""

    def base(self, place, rewritten_index, rewritten_terms):
        """The first word of ``place``; a block is the only element of its buffer."""
        terms = [
            _product(_uint(term), _literal(words))
            for term, (_original, words) in zip(rewritten_terms, place.terms)
        ]
        return _total(terms, place.offset)

    def length(self, words, place):
        left = A.BinaryOpNode(words, "-", _literal(place.offset))
        return A.BinaryOpNode(left, "/", _literal(place.shape.element.words))


def _total(terms, offset):
    """The sum of the expressions ``terms`` and of the number ``offset``."""
    if offset or not terms:
        terms = [*terms, _literal(offset)]
    expression = terms[0]
    for term in terms[1:]:
        expression = _sum(expression, term)
    return expression


class _Block(_Buffer):
    runtime = frozenset()  # the name of the runtime array at the block's end


def _block_attribute(variable):
    for attribute in getattr(variable, "attributes", None) or []:
        if attribute.name == _ATTRIBUTE and attribute.arguments:
            return attribute
    return None


def _spell_as_elements(node, blocks):
    """Write each use ``v`` of the ``blocks`` under ``node`` as ``v[0]``, and ``v[k]`` of an array as ``v[k][0]``."""
    for slot, key in list(child_slots(node)):
        child = get_child(node, slot, key)
        selected = isinstance(child, A.ArrayAccessNode)
        used = child.array_expr if selected else child
        block = blocks.get(getattr(used, "name", None))
        if (
            isinstance(used, A.IdentifierNode)
            and block is not None
            and block.array == selected
        ):
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            set_child(node, slot, key, A.ArrayAccessNode(child, zero))
            child = child.index_expr if selected else None
            if isinstance(child, A.IdentifierNode):
                child = None
        if isinstance(child, A.ASTNode):
            _spell_as_elements(child, blocks)


def _planned_blocks(program, layouts, split=frozenset()):
    """``name -> buffer`` of the blocks to split into words; blocks that std430 lays out alike become std430.

    Blocks of the structures ``split`` are split in any case.
    """
    structs = {struct.name: struct for struct in iter_structs(program)}
    shadowed = _declared_names(program)
    plans = {}
    for variable in getattr(program, "global_variables", None) or []:
        attribute = _block_attribute(variable)
        layout = attribute and str(getattr(attribute.arguments[0], "name", "")).lower()
        struct = structs.get(getattr(getattr(variable, "var_type", None), "name", None))
        if (
            layout not in layouts
            and not (layout == "std430" and struct is not None and struct.name in split)
            or not getattr(struct, "members", None)
            or variable.name in shadowed
        ):
            continue
        try:
            shape = _BlockShapes(program, layout).block(struct)
            native = _BlockShapes(program, "std430").block(struct)
        except StructuredLayoutUnsupportedError:
            continue
        if _places(shape) == _places(native) and struct.name not in split:
            attribute.arguments = [A.IdentifierNode("std430")]
        elif shape.lowerable:
            plans[variable.name] = plan_block(variable, struct, shape)
    return plans


def plan_block(variable, struct, shape, array=False):
    """The :class:`_Block` for the block ``variable`` of the structure ``struct``, whose layout is ``shape``."""
    marks = [item.name for item in variable.attributes or []]
    marks.extend(getattr(variable, "qualifiers", None) or [])
    readonly = any(str(mark).lower() == "readonly" for mark in marks)
    plan = _Block(variable.name, shape, readonly, array=array)
    last = struct.members[-1]
    if isinstance(last.member_type, A.ArrayType) and not last.member_type.size:
        plan.runtime = frozenset({last.name})
    return plan


def _places(shape):
    """What decides where the values of ``shape`` are: offsets, and strides of arrays and matrices."""
    members = tuple(
        (offset, _places(member)) for _name, member, offset in shape.members
    )
    element = shape.column if shape.form == "matrix" else shape.element
    return members, element and (element.words, _places(element))


def _buffer_of(element, plan, declaration):
    """The type of the buffer of ``element``s that stands for the block of ``plan``, or for each of an array."""
    wrapper = "StructuredBuffer" if plan.readonly else "RWStructuredBuffer"
    made = A.NamedType(wrapper, [element])
    return A.ArrayType(made, declaration.var_type.size) if plan.array else made


def lay_out_blocks_in_words(program, target) -> int:
    """Rewrite the storage blocks whose layout ``target`` cannot declare; returns how many."""
    layouts = _TARGETS.get(str(target or ""))
    if layouts is None or not isinstance(program, A.ShaderNode):
        return 0
    plans = _planned_blocks(program, layouts, lane_atomic_elements(program, target))
    return rewrite_blocks(program, target, plans, _BlockRewriter)


def rewrite_blocks(program, target, plans, rewriter_type) -> int:
    """Declare the blocks of ``plans``, ``name -> _Block``, as buffers of words; returns how many."""
    if not plans:
        return 0
    for function in iter_functions(program):
        if getattr(function, "body", None) is not None:
            _spell_as_elements(function.body, plans)

    for variable in program.global_variables:
        if variable.name in plans and _block_attribute(variable) is not None:
            # The accesses have the types of a buffer of one block now.
            block = A.NamedType(plans[variable.name].shape.name)
            variable.var_type = variable.vtype = _buffer_of(
                block, plans[variable.name], variable
            )

    def plan_buffer(declaration, inline):
        plan = plans.get(declaration.name)
        if inline or plan is None or _block_attribute(declaration) is None:
            return None
        declaration.var_type = declaration.vtype = _buffer_of(
            A.PrimitiveType("uint"), plan, declaration
        )
        declaration.qualifiers = [
            qualifier
            for qualifier in getattr(declaration, "qualifiers", None) or []
            if str(qualifier).lower() not in ("buffer", "readonly")
        ]
        declaration.attributes = [
            attribute
            for attribute in declaration.attributes
            if attribute.name not in (_ATTRIBUTE, "readonly")
        ]
        return plan

    count = rewrite_buffers(program, target, plan_buffer, rewriter_type)
    # Metal declares every structure, and has none that ends in an array without a size.
    normalizer = StorageBlockNormalizer(program, target)
    names = {plan.shape.name for plan in plans.values()}
    for struct in [s for s in iter_structs(program) if s.name in names]:
        normalizer.drop_unused_struct(struct)
    return count
