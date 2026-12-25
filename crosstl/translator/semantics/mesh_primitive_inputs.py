"""Fragment inputs that carry the per-primitive values of a mesh stage, for GLSL and SPIR-V.

Metal and HLSL state per primitive on the mesh stage alone: ``mesh<V, P, ...>`` and ``out primitives P p[64]``. The
fragment stage takes the members of ``P`` like any other input. GLSL and SPIR-V state it on both sides, and a fragment
input without ``perprimitiveEXT`` does not match the output (Vulkan, "Interface Matching").
:func:`mark_primitive_inputs` qualifies with ``perprimitive`` those members when the program holds the mesh stage:

* the members of a ``P`` nested in the fragment stage's input structure, as Metal programs write it;
* a member with the semantic of a member of ``P``, or its name if neither has a semantic.
"""

from __future__ import annotations

from .. import ast as A
from ..stage_utils import normalize_stage_name
from .argument_buffer_data import _type_names
from .hub_types import iter_structs
from .stage_varyings import semantic, stages

__all__ = ["mark_primitive_inputs", "reads_primitive_inputs"]

_TARGETS = frozenset({"opengl", "glsl", "vulkan", "spirv", "spir-v"})


def _entry_parameters(program, wanted):
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if normalize_stage_name(getattr(stage, "stage", None)) == wanted and entry:
            yield from entry.parameters or []


def _attribute_names(node):
    return {str(a.name).lower() for a in getattr(node, "attributes", None) or []}


def _key(member):
    return str(semantic(member) or member.name).lower()


def _vertex_output_types(program):
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if normalize_stage_name(getattr(stage, "stage", None)) == "vertex" and entry:
            yield from _type_names(entry.return_type)


def _nested_types(name, structs):
    found, pending = set(), [name]
    while pending:
        name = pending.pop()
        if name in structs and name not in found:
            found.add(name)
            for member in structs[name].members:
                pending.extend(_type_names(member.member_type))
    return found


def reads_primitive_inputs(program, stage_names) -> bool:
    """Whether the program's fragment stage, one of ``stage_names``, has a per-primitive member in its input."""
    if "fragment" not in stage_names:
        return False
    marked = {
        struct.name
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
        and any("perprimitive" in _attribute_names(m) for m in struct.members)
    }
    return bool(marked) and any(
        marked & set(_type_names(parameter.param_type))
        for parameter in _entry_parameters(program, "fragment")
    )


def mark_primitive_inputs(program, target) -> None:
    if str(target or "").lower() not in _TARGETS:
        return
    outputs = {"vertices": set(), "primitives": set()}
    for parameter in _entry_parameters(program, "mesh"):
        for role in outputs.keys() & _attribute_names(parameter):
            outputs[role].update(_type_names(parameter.param_type))
    if not outputs["primitives"]:
        return
    structs = {
        struct.name: struct
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
    }

    def keys(role):
        return {
            _key(member)
            for name in outputs[role] & structs.keys()
            for member in structs[name].members
        }

    # A program can feed the fragment stage from a vertex stage too, whose outputs are never per primitive.
    for name in _vertex_output_types(program):
        outputs["vertices"].update(_nested_types(name, structs))
    outputs["primitives"] -= outputs["vertices"]
    primitive, seen = keys("primitives") - keys("vertices"), set()

    def mark(name):
        if name in seen or name not in structs or name in outputs["vertices"]:
            return
        seen.add(name)
        for member in structs[name].members:
            inner = [n for n in _type_names(member.member_type) if n in structs]
            for nested in inner:
                mark(nested)
            built_in = _key(member).startswith(("gl_", "sv_"))
            if inner or built_in or "perprimitive" in _attribute_names(member):
                continue
            if name in outputs["primitives"] or _key(member) in primitive:
                member.attributes = [
                    *(member.attributes or []),
                    A.AttributeNode("perprimitive"),
                ]

    for parameter in _entry_parameters(program, "fragment"):
        for name in list(_type_names(parameter.param_type)):
            mark(name)
