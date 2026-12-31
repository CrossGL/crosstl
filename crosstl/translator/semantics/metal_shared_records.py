"""HLSL structures that a constant buffer and a structured buffer hold, in Metal output.

HLSL places the members of one structure by two rules: a constant buffer starts each array element and each column of a
matrix in a register of 16 bytes, and a structured buffer packs them. A Metal structure has one layout, so the generator
refused a program that uses such a structure in both (:mod:`..codegen.metal_hlsl_buffer_layout`):

.. code-block:: hlsl

    struct Light { float3 position; float weights[3]; };
    cbuffer Scene { Light sun; };
    StructuredBuffer<Light> lights;

:func:`split_shared_records` declares the structured buffer as ``uint`` words and reads and writes its members at their
offsets, as :mod:`.structured_layouts` does for the targets with other rules than HLSL's.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
)
from ..codegen.metal_hlsl_buffer_layout import MetalHlslBufferLayouts, same_storage
from .constant_buffers import constant_buffer_element
from .declared_types import _type_references
from .member_placements import _struct_name, _Structs, _variables
from .structured_layouts import (
    _buffer_type,
    _is_buffer_array,
    _queue_name,
    _Rewriter,
    _Shapes,
    _store_as_words,
    rewrite_buffers,
)

__all__ = ["placed_planner", "reached_structures", "split_shared_records"]


def _constant_buffers(program):
    """The constant buffers of ``program`` with HLSL's packing."""
    for block in program.cbuffers or []:
        if declared_buffer_layout(block.attributes) == HLSL_CBUFFER_LAYOUT:
            yield block
    for variable in _variables(program):
        if (
            constant_buffer_element(getattr(variable, "var_type", None)) is not None
            and declared_buffer_layout(variable.attributes) == HLSL_CBUFFER_LAYOUT
        ):
            yield variable


def reached_structures(roots, structs):
    """The names of the structures that ``roots`` hold, directly or inside of another."""
    pending, found = set(), set()
    for root in roots:
        pending |= _type_references(root, frozenset())
    while pending:
        name = pending.pop()
        if name in structs and name not in found:
            found.add(name)
            pending |= _type_references(structs[name], frozenset())
    return found


def placed_planner(program, structs):
    """The planner of the Metal declarations that ``program``'s constant buffers give their structures."""
    planner = MetalHlslBufferLayouts(None)
    for block in _constant_buffers(program):
        name, members = block.name, getattr(block, "members", None)
        if members is None:
            name = _struct_name(constant_buffer_element(block.var_type))
            members = structs.structs[name].members if name in structs.structs else []
        try:
            planner.find_shared_tails(structs.layout_type(name, members, True))
        except HlslLayoutError:
            continue  # The generator names what it can't place.
    return planner


def _has_two_forms(planner, structs, struct):
    """Whether Metal declares ``struct`` in another way for a constant buffer than for a structured buffer."""
    try:
        layout_type = structs.layout_type(struct.name, struct.members, True)
        plans = [
            planner.plan_members(struct.name, layout_type, HLSL_CBUFFER_LAYOUT),
            MetalHlslBufferLayouts(None).plan_members(
                struct.name, layout_type, HLSL_STRUCTURED_LAYOUT
            ),
        ]
    except HlslLayoutError:
        return False  # The generator names what it can't place.
    return not same_storage(*plans)


def split_shared_records(program, target) -> int:
    """Store the structured buffers of ``program`` as words whose structures a constant buffer holds in another form;
    returns how many."""
    if target != "metal" or not isinstance(program, A.ShaderNode):
        return 0
    structs = _Structs(program)
    if not structs.structs:
        return 0
    blocks = list(_constant_buffers(program))
    shared = reached_structures(blocks, structs.structs) if blocks else set()
    planner = placed_planner(program, structs) if shared else None
    split = {
        name
        for name in shared
        if _has_two_forms(planner, structs, structs.structs[name])
    }
    if not split:
        return 0
    shapes = _Shapes(program, "hlsl")

    def plan(declaration, inline):
        found = _buffer_type(declaration)
        if found is None or split.isdisjoint(
            reached_structures([declaration], structs.structs)
        ):
            return None
        slot, var_type, element, _source = found
        shape = shapes.of(element, f"structured buffer {declaration.name}")
        if not shape.lowerable:
            return None  # The generator refuses the structure's two layouts.
        return _store_as_words(
            declaration,
            slot,
            var_type,
            shape,
            inline,
            _queue_name(var_type),
            _is_buffer_array(slot, var_type),
        )

    return rewrite_buffers(program, target, plan, _Rewriter)
