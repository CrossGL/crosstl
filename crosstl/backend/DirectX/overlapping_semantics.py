"""Stage structures whose semantics overlap, imported by location.

A semantic names as many registers as its member needs: ``float3 colours[2] : TEXCOORD2`` takes ``TEXCOORD2`` and
``TEXCOORD3``. Direct3D refuses a second member at ``TEXCOORD3``. DXC accepts it for Vulkan, which links the stages by
location, so shaders written for Vulkan have such structures. Their members are imported with a location only:
``[[vk::location(N)]]`` where the members carry it, else the location DXC's SPIR-V output gives, which counts up in the
order of the members.
"""

from __future__ import annotations

import re

from .vk_locations import vk_location_index

__all__ = ["HLSLOverlappingSemanticMixin"]

_SEMANTIC = re.compile(r"([A-Za-z_]\w*?)(\d*)")


def _overlap(ranges):
    ends = {}
    for name, start, size in sorted(ranges):
        if start < ends.get(name, 0):
            return True
        ends[name] = start + size
    return False


class HLSLOverlappingSemanticMixin:
    """Members of ``HLSLToCrossGLConverter`` that find the locations of overlapping stage structures."""

    def overlapping_semantic_location(self, member):
        """The location that replaces the semantic of ``member``, or ``None`` where its structure has no overlap."""
        if self.overlapping_semantic_locations is None:
            self.overlapping_semantic_locations = {}
            for struct in self.stage_structure_program.structs or []:
                self.overlapping_semantic_locations.update(
                    self.locate_overlapping_semantics(struct)
                )
        return self.overlapping_semantic_locations.get(id(member))

    def locate_overlapping_semantics(self, struct):
        """``{id(member): location}`` for a structure whose semantics overlap, else an empty dictionary."""
        registers, members = [], []
        for member in getattr(struct, "members", None) or []:
            match = _SEMANTIC.fullmatch(str(getattr(member, "semantic", None) or ""))
            if match is None:
                return {}
            name = match[1].lower()
            if name.startswith("sv_"):
                continue
            size = self.stage_member_registers(member)
            if size is None:
                return {}
            registers.append((name, int(match[2] or 0), size))
            members.append(member)
        if not _overlap(registers):
            return {}
        owner = f"a member of '{getattr(struct, 'name', '<struct>')}'"
        locations = [vk_location_index(self, member, owner) for member in members]
        if all(location is None for location in locations):
            sizes = [size for _name, _start, size in registers]
            locations = [sum(sizes[:index]) for index in range(len(sizes))]
        elif None in locations or _overlap(
            ("", location, size)
            for location, (_name, _start, size) in zip(locations, registers)
        ):
            return {}
        return {id(member): location for member, location in zip(members, locations)}

    def stage_member_registers(self, member):
        """How many registers ``member`` takes in a stage interface, or ``None`` where that is not known."""
        count = 1
        for size in getattr(member, "array_sizes", None) or []:
            text = str(getattr(size, "value", size)).strip()
            if not text.isdigit():
                return None
            count *= int(text)
        shape = self.hlsl_matrix_shape(member.vtype)
        if shape is not None:
            scalar, rows, width = shape
            count *= rows
        else:
            text = self.canonical_composite_type(
                self.resolve_type_alias(str(member.vtype).strip())
            )
            if self.numeric_type_family(text) is None:
                return None
            scalar, width = text, self.numeric_vector_component_count(text) or 1
        return count * (2 if str(scalar).startswith("double") and width > 2 else 1)
