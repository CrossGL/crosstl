"""Slang constant blocks read from 16-byte registers where slangc's own layout would move their members.

slangc lays a ``cbuffer`` out by std140 for SPIR-V, and a ``packoffset`` moves only the block's own members. A block
that CrossGL lays out by other rules, ``@ buffer_layout(metal)``, ``scalar``, ``std430`` or HLSL packing, may hold
arrays, matrices and structs whose insides std140 places elsewhere, and MSL puts the ``float`` after a ``float3`` at
byte 16, where std140 puts it at byte 12. The generator wrote such a block as a plain ``cbuffer`` and read other bytes
than the host had written.

:class:`SlangBlockRegisters` declares the block as ``uint4`` registers, as HLSL output does
(:mod:`.hlsl_glsl_block_registers`): every member becomes a ``static`` global of its own name, and a loader assigns
the members from the words at the offsets the block's layout gives them. Each stage entry calls the loaders of the
blocks that it or a function it calls reads, so an entry point binds no block of another one.
"""

from __future__ import annotations

from ..ast import IdentifierNode
from .generic_function_utils import iter_function_nodes
from .glsl_block_layout import (
    STD140_LAYOUT,
    declared_buffer_layout,
)
from .glsl_hlsl_cbuffer import layout_scalar_offsets
from .hlsl_buffer_layout import HLSL_CBUFFER_LAYOUT, HlslLayoutError
from .hlsl_glsl_block_registers import HlslGlslBlockRegisters
from .slang_hlsl_cbuffer_layout import (
    slang_block_layout_type,
    slang_packoffset_places,
)

__all__ = ["SlangBlockRegisters"]


class SlangBlockRegisters(HlslGlslBlockRegisters):
    """The register blocks of one program."""

    def __init__(self, codegen, program):
        self.codegen = codegen
        self.program = program
        self.loaders = {}
        self._names_by_function = None

    def generate_hlsl_cbuffer_member_declaration(self, member):
        """The declaration of the ``static`` global that holds ``member``."""
        type_name = self.codegen.convert_type_node_to_string(member.member_type)
        self.codegen.variable_types[member.name] = type_name
        return self.codegen.format_declaration(
            self.codegen.convert_type(type_name), member.name
        )

    def declaration(self, node, head):
        """The block ``node`` as registers behind ``head``, or ``None`` where a ``cbuffer`` places its members."""
        layout = declared_buffer_layout(getattr(node, "attributes", None))
        if layout in (None, STD140_LAYOUT):
            return None
        if layout == HLSL_CBUFFER_LAYOUT and slang_packoffset_places(
            self.codegen, node
        ):
            return None
        try:
            layout_type = slang_block_layout_type(self.codegen, node)
            offsets = layout_scalar_offsets(layout_type, layout)
        except HlslLayoutError as error:
            self.codegen.refuse_lowering(
                f"Slang constant buffer '{node.name}' with the {layout} layout: {error}"
            )
            return None
        try:
            if offsets == layout_scalar_offsets(
                layout_type, STD140_LAYOUT
            ) and not _places_inside(layout_type):
                return None
        except HlslLayoutError:
            pass  # std140 has no place for a packed vector.
        return self.registers(node, head, layout, layout_type)

    def registers(self, node, head, layout, layout_type):
        """The registers of ``node``, its members as ``static`` globals, and the function that loads them."""
        code = self.hlsl_glsl_block_register_code(node, layout, layout_type)
        self.loaders[code.loader_name] = {member.name for member in node.members}
        return (
            f"{head} {{\n    uint4 {code.registers}[{code.register_count}];\n}};\n"
            f"{code.statics}{code.word_reader}"
            f"void {code.loader_name}()\n{{\n{code.loader_body}}}"
        )

    def loads(self, function):
        """The statements that load the blocks the entry point ``function`` reads."""
        if not self.loaders:
            return []
        names = self._read_names(function)
        return [
            f"{loader}();"
            for loader, members in self.loaders.items()
            if members & names
        ]

    def _read_names(self, function):
        """The names ``function`` and the functions it calls mention."""
        if self._names_by_function is None:
            self._names_by_function = {}
            for other in iter_function_nodes(self.program):
                names = self._names_by_function.setdefault(other.name, set())
                names |= _mentioned(other)
        found, pending = set(), _mentioned(function)
        while pending:
            name = pending.pop()
            if name not in found:
                found.add(name)
                pending |= self._names_by_function.get(name, set())
        return found


def _places_inside(layout_type):
    """Whether a member of ``layout_type`` holds a structure whose own members name their bytes, which no Slang
    ``cbuffer`` keeps."""
    pending = [member_type for _name, member_type in layout_type.members]
    while pending:
        inner = pending.pop()
        if any(offset is not None for offset in getattr(inner, "offsets", None) or ()):
            return True
        pending.extend(member[1] for member in getattr(inner, "members", None) or ())
        element = getattr(inner, "element", None)
        if element is not None:
            pending.append(element)
    return False


def _mentioned(function):
    return {node.name for node in function.walk() if isinstance(node, IdentifierNode)}
