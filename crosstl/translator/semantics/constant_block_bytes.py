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

A target that has no declaration for such a layout copied the whole block into variables of each thread before the first
read: HLSL, GLSL and Slang read ``__constant__ float table[4096]`` of a CUDA program 4,096 times to use one element.
The arrays that the host of a CUDA or HIP program writes are therefore read from the words too, whatever they hold.
SPIR-V needs no optional layout for a block of words, where C's spacing of a ``float`` array takes one.

The Metal importer marks a reference whose members MSL places elsewhere than std140 does. In
``struct Args { float4 scale; half bias; }`` every member starts at the same byte in both, but a target that gives
``bias`` 32 bits reads the two bytes after it too, so :func:`mark_narrow_references` marks such a reference as well.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.hlsl_entry_arguments import entry_argument_owners
from .bfloat16 import bfloat16_type
from .constant_reference_layouts import (
    is_constant_reference,
    is_stage_entry,
    stage_entry_ids,
)
from .device_private_globals import _make_names_unique, _redeclares
from .hub_types import BOOL, iter_functions, iter_structs, type_from_node
from .memory_pointers import lowered_program
from .memory_views import layout_rules
from .narrow_storage import (
    NarrowBufferLayoutError,
    keeps_source_layout,
    reports_constant_layouts,
)
from .structured_layouts import StructuredLayoutUnsupportedError, _layout, _Shapes

__all__ = ["TARGETS", "mark_narrow_references", "read_constant_block_bytes"]

TARGETS = frozenset({"slang", "spirv", "vulkan", "wgsl"})
# Targets whose own declaration of a constant block gives 8- and 16-bit values 32 bits.
_WIDENING_TARGETS = frozenset({"spirv", "vulkan", "wgsl"})
# The targets that read the arrays of a CUDA or HIP host from words.
ARRAY_TARGETS = TARGETS | {"directx", "hlsl", "opengl", "glsl", "gles", "essl", "rust"}


def _is_narrow(value_type, structs, active=(), bits=16):
    """Whether a value of ``value_type`` has a scalar of up to ``bits`` bits, 8 or 16, in Metal's memory."""
    if isinstance(value_type, A.ArrayType):
        return _is_narrow(value_type.element_type, structs, active, bits)
    if isinstance(value_type, A.MatrixType):
        return _is_narrow(value_type.element_type, structs, active, bits)
    if bfloat16_type(value_type) is not None:
        return bits == 16
    if str(getattr(value_type, "name", "")).startswith("f16mat"):
        return bits == 16
    scalar = type_from_node(value_type)
    if scalar is not None:
        return scalar.kind == "b" or scalar.bits <= bits
    name = getattr(value_type, "name", None)
    if name not in structs or name in active:
        return False
    if isinstance(structs[name], A.EnumNode):
        # An enumeration takes the bytes of its underlying type, which is ``int`` unless it states one.
        underlying = structs[name].underlying_type
        return underlying is not None and _is_narrow(underlying, structs, active, bits)
    return any(
        _is_narrow(member.member_type, structs, (*active, name), bits)
        for member in getattr(structs[name], "members", None) or []
    )


def _spaces_elements(shape):
    """Whether ``shape`` has an array of vectors or structures that are not a multiple of 16 bytes apart."""
    if shape.form == "array":
        element = shape.element
        return _spaces_elements(element) or (
            element.form not in ("array", "scalar") and element.stride % 16 != 0
        )
    return any(_spaces_elements(member) for _name, member, _at in shape.members)


def _is_no_uniform(value_type, shapes):
    """Whether WGSL's own declaration of ``value_type`` is no uniform with the bytes of Metal (WGSL section 14.4.4).

    The importer marks a reference where a member lies elsewhere than under std140. In ``struct Args { float2 a[1];
    float4 b; }`` none does, since an array of one element has no second one, but WGSL allows a stride of 16 bytes only
    (the generator pads arrays of scalars). In ``struct Args { float3 a; Part b; }`` a ``Part`` of one ``int`` lies at
    byte 16 under both rules, and at byte 12 in WGSL.
    """
    try:
        shape = shapes.of(value_type, "a constant reference")
        return (
            _spaces_elements(shape)
            or _layout(shape, "std430")[2] != _layout(shape, "metal")[2]
        )
    except StructuredLayoutUnsupportedError:
        return False


def mark_narrow_references(program, target, source="") -> None:
    """Mark the constant references of ``program`` that hold narrow values with the layout of MSL.

    Those that WGSL would refuse as a uniform, or lay out with other rules, are marked too and read from registers.
    """
    if not isinstance(program, A.ShaderNode) or layout_rules(source) != "metal":
        return
    # HLSL has types of 16 bits, and none of 8.
    bits = 16
    if target not in TARGETS:
        if reports_constant_layouts(program):
            return
        if target in ("directx", "hlsl"):
            bits = 8
        elif target != "opengl" or not keeps_source_layout(program):
            return
    structs = {struct.name: struct for struct in iter_structs(program)}
    shapes = _Shapes(program, "metal") if target == "wgsl" else None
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
                value != BOOL  # see bool_storage.py
                and declared_buffer_layout(parameter.attributes) is None
                and not getattr(parameter.param_type, "is_mutable", False)
                and (
                    _is_narrow(held, structs, bits=bits)
                    or (shapes is not None and _is_no_uniform(held, shapes))
                )
            ):
                parameter.attributes = [
                    *(parameter.attributes or []),
                    A.AttributeNode("buffer_layout", [A.IdentifierNode("metal")]),
                ]


def _holds_array(value_type, structs, active=()):
    """Whether a value of ``value_type`` is an array or has a member that holds one."""
    if isinstance(value_type, A.ArrayType):
        return True
    name = getattr(value_type, "name", None)
    if name not in structs or name in active:
        return False
    return any(
        _holds_array(member.member_type, structs, (*active, name))
        for member in getattr(structs[name], "members", None) or []
    )


def _holds_double(value_type, structs, active=()):
    """Whether a value of ``value_type`` has a 64-bit floating-point number in it."""
    while isinstance(value_type, A.ArrayType):
        value_type = value_type.element_type
    name = getattr(value_type, "name", None)
    if name in structs and name not in active:
        return any(
            _holds_double(member.member_type, structs, (*active, name))
            for member in getattr(structs[name], "members", None) or []
        )
    value = type_from_node(value_type)
    return value is not None and value.kind == "f" and value.bits == 64


def _has_parameter(function, member):
    return any(p.name == member.name for p in function.parameters or [])


def _worded_blocks(program, target, source, arguments):
    """The names of the values that the constant blocks to read from words hold.

    Without ``arguments``, the blocks of a kernel's own arguments are left out.
    """
    structs = {struct.name: struct for struct in iter_structs(program)}
    held = {
        block.members[0].name: block.members[0]
        for block in getattr(program, "cbuffers", None) or []
        if len(block.members) == 1
        and declared_buffer_layout(block.attributes) == "metal"
        and (arguments or not entry_argument_owners(block))
    }
    narrow = {name for name, m in held.items() if _is_narrow(m.member_type, structs)}
    if layout_rules(source) == "cuda":
        if target not in ARRAY_TARGETS:
            return set()
        return narrow | {
            name for name, m in held.items() if _holds_array(m.member_type, structs)
        }
    # CrossGL declares ``__constant__`` memory as an array in the uniform address space. The rules of its source place
    # packed vectors in structures only.
    arrays = {
        name for name, m in held.items() if isinstance(m.member_type, A.ArrayType)
    }
    placed = {
        name
        for name in arrays
        if not any(a.name == "packed" for a in held[name].attributes or [])
    }
    if target in TARGETS or (target == "opengl" and keeps_source_layout(program)):
        placed |= narrow - arrays
    return placed if target in ARRAY_TARGETS else set()


def read_constant_block_bytes(program, target, source="", arguments=True) -> None:
    """Declare the constant blocks of ``program`` with narrow members or arrays as words, and read them from those.

    ``arguments`` includes the blocks that hold the arguments of one kernel.
    """
    if not isinstance(program, A.ShaderNode):
        return
    if layout_rules(source) not in ("cuda", "metal"):
        return
    blocks = _worded_blocks(program, target, source, arguments)
    if not blocks:
        return
    # A local variable or parameter with the name of a block hides it in part of a function.
    members = [
        block.members[0]
        for block in program.cbuffers
        if block.members and block.members[0].name in blocks
    ]
    functions = list(iter_functions(program))
    for member in members:
        # A Metal block is a parameter of its kernel, and another function's parameter of that name is no block.
        hiding = [
            function
            for function in functions
            if (layout_rules(source) == "cuda" or not _has_parameter(function, member))
            and _redeclares(function, member.name)
        ]
        if hiding:
            _make_names_unique(program, functions, [member])
    blocks = {member.name for member in members}
    lowered = lowered_program(copy.deepcopy(program), target, source, blocks)
    if lowered is None:
        # Two words of a block have no form as a double. The generators read a table of doubles themselves.
        structs = {struct.name: struct for struct in iter_structs(program)}
        doubles = {m.name for m in members if _holds_double(m.member_type, structs)}
        if doubles and doubles != blocks:
            blocks -= doubles
            lowered = lowered_program(copy.deepcopy(program), target, source, blocks)
    if lowered is not None:
        vars(program).update(vars(lowered))
    elif target in _WIDENING_TARGETS and layout_rules(source) == "metal":
        structs = {struct.name: struct for struct in iter_structs(program)}
        for member in members:
            if _is_narrow(member.member_type, structs):
                raise NarrowBufferLayoutError(
                    f"the constant argument '{member.name}' holds 8- or 16-bit values, which {target} output reads "
                    "from words of 32 bits, and a pointer or a type of this program has no form on those words",
                    target=target,
                )
