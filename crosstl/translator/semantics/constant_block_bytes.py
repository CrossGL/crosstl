"""Constant blocks with members of one or two bytes, read from the words that hold them.

A Metal ``constant Args& args`` lays out ``bool``, ``short``, ``uchar`` and ``half`` members in one or two bytes
(MSL 3.2 table 2.1). A uniform block has no such member in SPIR-V without optional features, in WGSL or in Slang's
constant buffers, and their output refused the shader. The HLSL generator reads the registers of such a block itself.
OpenGL output gives narrow members 32 bits, as it does in storage buffers, unless the program keeps the source's bytes
(:mod:`.narrow_storage`).

.. code-block:: c

    struct Args { int count; bool wrap; short step; };     cbuffer args_block { uvec4 args[1]; }
    ... args.wrap ? args.step : 1                          ... (args[0].y & 255u) != 0u ? int16(...) : 1

:func:`read_constant_block_bytes` declares such a block as the 32-bit words of the same bytes and writes each read of
a member on them, as :mod:`.memory_views` does for storage buffers.

The Metal importer marks a reference whose members MSL places elsewhere than std140 does. In
``struct Args { float4 scale; half bias; }`` every member starts at the same byte in both, but a target that gives
``bias`` 32 bits reads the two bytes after it too, so :func:`mark_narrow_references` marks such a reference as well.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from .bfloat16 import bfloat16_type
from .constant_reference_layouts import (
    is_constant_reference,
    is_stage_entry,
    stage_entry_ids,
)
from .hub_types import BOOL, iter_functions, iter_structs, type_from_node
from .memory_pointers import lowered_program
from .memory_views import layout_rules
from .narrow_storage import keeps_source_layout

__all__ = ["TARGETS", "mark_narrow_references", "read_constant_block_bytes"]

TARGETS = frozenset({"slang", "spirv", "vulkan", "wgsl"})


def _is_narrow(value_type, structs, active=()):
    """Whether a value of ``value_type`` has a scalar that takes one or two bytes in Metal's memory."""
    if isinstance(value_type, A.ArrayType):
        return _is_narrow(value_type.element_type, structs, active)
    if bfloat16_type(value_type) is not None:
        return True
    scalar = type_from_node(value_type)
    if scalar is not None:
        return scalar.kind == "b" or scalar.bits < 32
    name = getattr(value_type, "name", None)
    if name not in structs or name in active:
        return False
    if isinstance(structs[name], A.EnumNode):
        # An enumeration takes the bytes of its underlying type, which is ``int`` unless it states one.
        underlying = structs[name].underlying_type
        return underlying is not None and _is_narrow(underlying, structs, active)
    return any(
        _is_narrow(member.member_type, structs, (*active, name))
        for member in getattr(structs[name], "members", None) or []
    )


def mark_narrow_references(program, target, source="") -> None:
    """Mark the constant references of ``program`` that hold narrow values with the layout of MSL."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    if layout_rules(source) != "metal":
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    entries = stage_entry_ids(program)
    for function in iter_functions(program):
        if not is_stage_entry(function, entries):
            continue
        for parameter in function.parameters or []:
            if not is_constant_reference(parameter):
                continue
            held = parameter.param_type.referenced_type
            value = type_from_node(held)
            if (
                (value is None or value.scalar != BOOL)  # see bool_storage.py
                and declared_buffer_layout(parameter.attributes) is None
                and not getattr(parameter.param_type, "is_mutable", False)
                and _is_narrow(held, structs)
            ):
                parameter.attributes = [
                    *(parameter.attributes or []),
                    A.AttributeNode("buffer_layout", [A.IdentifierNode("metal")]),
                ]


def _narrow_blocks(program):
    """The names of the structures that the constant blocks with narrow members hold."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    return {
        block.members[0].name
        for block in getattr(program, "cbuffers", None) or []
        if len(block.members) == 1
        and declared_buffer_layout(block.attributes) == "metal"
        and not isinstance(block.members[0].member_type, A.ArrayType)
        and _is_narrow(block.members[0].member_type, structs)
    }


def read_constant_block_bytes(program, target, source="") -> None:
    """Declare the constant blocks of ``program`` with narrow members as words, and read the members from them."""
    if not isinstance(program, A.ShaderNode):
        return
    if target not in TARGETS and not (
        target == "opengl" and keeps_source_layout(program)
    ):
        return
    if layout_rules(source) != "metal":
        return
    blocks = _narrow_blocks(program)
    if not blocks:
        return
    lowered = lowered_program(copy.deepcopy(program), target, source, blocks)
    if lowered is not None:
        vars(program).update(vars(lowered))
