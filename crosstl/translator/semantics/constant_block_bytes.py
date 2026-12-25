"""Constant blocks with members of one or two bytes, read from the words that hold them.

A Metal ``constant Args& args`` lays out ``bool``, ``short``, ``uchar`` and ``half`` members in one or two bytes
(MSL 3.2 table 2.1). A uniform block has no such member in SPIR-V without optional features, in WGSL or in Slang's
constant buffers, and their output refused the shader. HLSL has no type of 8 bits, and its generator reads blocks of
wider members itself (``codegen/hlsl_glsl_block_registers.py``). OpenGL output gives narrow members 32 bits, as it does
in storage buffers, unless the program keeps the source's bytes (:mod:`.narrow_storage`).

.. code-block:: c

    struct Args { int count; bool wrap; short step; };     cbuffer args_block { uvec4 args[1]; }
    ... args.wrap ? args.step : 1                          ... (args[0].y & 255u) != 0u ? int16(...) : 1

:func:`read_constant_block_bytes` declares such a block as the 32-bit words of the same bytes and writes each read of
a member on them, as :mod:`.memory_views` does for storage buffers.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from .hub_types import iter_structs, type_from_node
from .memory_pointers import lowered_program
from .memory_views import layout_rules
from .narrow_storage import keeps_source_layout

__all__ = ["TARGETS", "read_constant_block_bytes"]

TARGETS = frozenset({"slang", "spirv", "vulkan", "wgsl", "directx"})


def _is_narrow(value_type, structs, bytes_only, active=()):
    """Whether a value of ``value_type`` has a scalar that takes one or two bytes in Metal's memory.

    ``bytes_only`` asks for a number of one byte.
    """
    if isinstance(value_type, A.ArrayType):
        return _is_narrow(value_type.element_type, structs, bytes_only, active)
    scalar = type_from_node(value_type)
    if scalar is not None:
        if bytes_only:
            return scalar.kind != "b" and scalar.bits < 16
        return scalar.kind == "b" or scalar.bits < 32
    name = getattr(value_type, "name", None)
    if name not in structs or name in active:
        return False
    return any(
        _is_narrow(member.member_type, structs, bytes_only, (*active, name))
        for member in structs[name].members
    )


def _narrow_blocks(program, bytes_only):
    """The names of the structures that the constant blocks with narrow members hold."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    return {
        block.members[0].name
        for block in getattr(program, "cbuffers", None) or []
        if len(block.members) == 1
        and declared_buffer_layout(block.attributes) == "metal"
        and not isinstance(block.members[0].member_type, A.ArrayType)
        and _is_narrow(block.members[0].member_type, structs, bytes_only)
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
    blocks = _narrow_blocks(program, bytes_only=target == "directx")
    if not blocks:
        return
    lowered = lowered_program(copy.deepcopy(program), target, source, blocks)
    if lowered is not None:
        vars(program).update(vars(lowered))
