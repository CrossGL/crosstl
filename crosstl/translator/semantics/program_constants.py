"""HLSL's loose program constants, gathered into the constant buffer they belong to.

A module variable without ``static`` is a member of HLSL's implicit ``$Globals`` constant buffer, whose value the host
sets. The importer marks such a variable ``@hlsl_program_constant``, which HLSL and Slang output write as they found
it, GLSL output as a plain uniform and Metal output as a block of its own. SPIR-V and WGSL have no loose constants:
their generators declared a private variable nothing ever wrote, so every read gave zero.

:func:`gather_program_constants` declares one ``cbuffer`` with these variables as members, in the order of the source
and with HLSL's constant buffer layout, as DXC does. The members keep their names, so references stay as they are.

``float4 Tint : register(c4);`` places a member at register 4 of the buffer, and DXC puts those without a register
behind the last of the others. Metal and Slang output have no such place for a loose variable, so they get the block
too when a variable names one, and every member then its own ``packoffset``.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.buffer_member_layout import packoffset_bytes, packoffset_text
from ..codegen.glsl_block_layout import crossgl_struct_layout_type
from ..codegen.hlsl_buffer_layout import cbuffer_placement
from .compute_entry_values import _global_names, _unique
from .member_placements import _Structs
from .uniform_variables import literal_counts

__all__ = ["gather_program_constants", "is_program_constant", "program_constant_byte"]

TARGETS = frozenset({"vulkan", "spirv", "wgsl"})
# Targets with loose variables, which cannot say where one lies.
_UNPLACED_TARGETS = frozenset({"metal", "slang"})
_MARK = "hlsl_program_constant"


def is_program_constant(node) -> bool:
    """Whether ``node`` is a loose program constant of HLSL source."""
    return isinstance(node, A.VariableNode) and any(
        str(getattr(attribute, "name", "")).lower() == _MARK
        for attribute in getattr(node, "attributes", None) or []
    )


def gather_program_constants(program, target) -> None:
    """Declare the ``@hlsl_program_constant`` variables of ``program`` as one constant buffer for ``target``."""
    target = str(target or "").lower()
    if target not in TARGETS | _UNPLACED_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    variables = [
        item
        for item in getattr(program, "global_variables", None) or []
        if is_program_constant(item)
    ]
    placed = any(program_constant_byte(variable) is not None for variable in variables)
    if not variables or not (placed or target in TARGETS):
        return
    members = []
    for variable in variables:
        program.global_variables.remove(variable)
        literal_counts(variable.var_type)
        attributes = [
            attribute
            for attribute in variable.attributes
            if str(getattr(attribute, "name", "")).lower() != _MARK
            and not (placed and _register_byte(attribute) is not None)
        ]
        members.append(
            A.StructMemberNode(variable.name, variable.var_type, attributes=attributes)
        )
    if placed:
        _place(
            program,
            members,
            [program_constant_byte(variable) for variable in variables],
        )
    block = A.StructNode(
        _unique("Globals", _global_names(program)),
        members,
        attributes=[
            A.AttributeNode("buffer_layout", [A.IdentifierNode("hlsl_cbuffer")])
        ],
    )
    block.is_cbuffer = True
    block.source_location = getattr(variables[0], "source_location", None)
    program.cbuffers = [block, *(getattr(program, "cbuffers", None) or [])]


def _register_byte(attribute):
    """The byte that ``@register(c4)`` names, or ``None`` for another attribute or register."""
    arguments = getattr(attribute, "arguments", None) or []
    if str(getattr(attribute, "name", "")).lower() != "register" or not arguments:
        return None
    text = str(getattr(arguments[0], "name", ""))
    if text[:1].lower() != "c" or not text[1:].isdigit():
        return None
    return packoffset_bytes(A.IdentifierNode(text.lower()))


def program_constant_byte(variable):
    """The byte of ``$Globals`` where ``variable`` says it lies, or ``None``."""
    for attribute in getattr(variable, "attributes", None) or []:
        byte = _register_byte(attribute)
        if byte is not None:
            return byte
    return None


def _place(program, members, bytes_):
    """Give each of ``members`` its ``packoffset``: at its byte, or behind all that have one."""
    structs = _Structs(program)
    types = [
        member_type
        for _name, member_type in crossgl_struct_layout_type(
            "Globals",
            structs.tuples(members, False),
            lambda name: structs.members(name, False),
        ).members
    ]
    end = 0
    for member_type, byte in zip(types, bytes_):
        if byte is not None:
            end = max(end, sum(cbuffer_placement(member_type, byte)))
    for index, member_type in enumerate(types):
        if bytes_[index] is None:
            bytes_[index], size = cbuffer_placement(member_type, end)
            end = bytes_[index] + size
        members[index].attributes.append(
            A.AttributeNode(
                "packoffset", [A.IdentifierNode(packoffset_text(bytes_[index]))]
            )
        )
