"""The inputs and outputs of rust-gpu vertex and fragment entry points, with their directions and locations.

rust-gpu declares a stage's interface as parameters of its entry point: a value parameter (``uv: Vec2``) is an input
and a ``&mut`` one (``color: &mut Vec4``) an output, unless its attribute names a resource. A parameter that is no
built-in gets the next location of its direction, from left to right, and ``#[spirv(location = N)]`` starts again
from ``N``. A matrix takes a location per column and an array one per element
(``rustc_codegen_spirv``, ``codegen_cx/entry.rs``, ``declare_shader_interface_for_param``).

The importer wrote neither. An output with a location, a built-in one such as ``#[spirv(frag_depth)]`` or a vertex
output became an input, two colour outputs became the same attachment, and an input had no location, which HLSL
output needs for its semantic. A lone colour output at location 0 stays ``@gl_FragColor``.

A structure parameter is CrossGL's own form, whose members carry the interface; it is left as it is, and so are the
other parameters of its direction, because rust-gpu gives a structure's members no locations of their own.
"""

from __future__ import annotations

import re

from .import_tables import RUST_INTERPOLATION_SEMANTICS
from .primitive_stages import PRIMITIVE_STAGES, TASK_PAYLOAD

__all__ = ["RustStageInterfaceMixin"]

_STAGES = frozenset({"vertex", "fragment"}) | PRIMITIVE_STAGES
_INTERPOLATION = frozenset(RUST_INTERPOLATION_SEMANTICS.values())
_LOCATION = re.compile(r"location\((\d+)\)")
_MATRIX = re.compile(r"d?mat([234])(?:x[234])?")
_ARRAY = re.compile(r"\[(\w*)\]")


def _semantics(text):
    return [part.strip() for part in str(text or "").split(" @ ") if part.strip()]


class RustStageInterfaceMixin:
    """Gives each interface parameter of a vertex or fragment entry its direction and location."""

    def stage_interface(self, params, shader_type):
        """``{id(param): (qualifier, semantic)}`` of the interface parameters of a ``shader_type`` entry."""
        if str(shader_type).lower() not in _STAGES:
            return {}
        interface, located = {}, {"": [], "out": []}
        structured = set()
        for param in params:
            attributes = getattr(param, "attributes", [])
            if TASK_PAYLOAD in self.spirv_attribute_args(param):
                continue
            if self.get_parameter_qualifier_from_attributes(attributes):
                continue
            raw_type = str(getattr(param, "vtype", "")).strip()
            mutable = re.match(r"&\s*(?:'\w+\s+)?mut\b", raw_type) is not None
            if raw_type.startswith("&") and not mutable:
                continue
            direction = "out" if mutable else ""
            param_type = str(
                self.normalize_parameter_type(param.vtype, None, attributes=attributes)
            )
            if re.split(r"[\s<\[]", param_type, maxsplit=1)[0] in (
                self.struct_member_types
            ):
                structured.add(direction)
                continue
            semantic = self.get_semantic_from_attributes(attributes)
            names = _semantics(semantic)
            locations = [_LOCATION.fullmatch(name) for name in names]
            if all(
                location or name in _INTERPOLATION
                for name, location in zip(names, locations)
            ):
                explicit = next((int(m[1]) for m in locations if m), None)
                located[direction].append((param, param_type, semantic, explicit))
            elif any(name.startswith("gl_") for name in names):
                interface[id(param)] = (direction, semantic)
        for direction, variables in located.items():
            if direction in structured:
                continue
            interface.update(
                self._interface_locations(variables, direction, str(shader_type))
            )
        return interface

    def _interface_locations(self, variables, direction, shader_type):
        """``{id(param): (qualifier, semantic)}`` with a location for each of ``variables``, in order."""
        placed, location = {}, 0
        for param, param_type, semantic, explicit in variables:
            if explicit is not None:
                location = explicit
            elif location is None:
                self.refuse_import(
                    f"stage interface: '{param.name}' takes the location after an array whose size is not a "
                    "literal"
                )
                break
            elif (
                direction == "out"
                and shader_type.lower() == "fragment"
                and len(variables) == 1
            ):
                semantic = f"{semantic} @ gl_FragColor"
            else:
                semantic = f"{semantic} @ location({location})"
            placed[id(param)] = (direction, semantic)
            count = self._location_count(param_type)
            location = None if count is None else location + count
        return placed

    def _location_count(self, param_type):
        """How many locations a variable of ``param_type`` takes, or ``None`` when an array size is not a literal."""
        crossgl_type = str(self.map_type(param_type))
        matrix = _MATRIX.fullmatch(crossgl_type.split("[", 1)[0].strip())
        count = int(matrix[1]) if matrix else 1
        for size in _ARRAY.findall(crossgl_type):
            if not size.isdigit():
                return None
            count *= int(size)
        return count
