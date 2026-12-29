"""A fragment position with two or three components, for targets whose position always has four.

Slang and FXC accept ``float2 p : SV_Position`` in a pixel shader, and CrossGL accepts ``vec2 p @ gl_FragCoord``. DXC,
Metal and WGSL demand four components, and ``gl_FragCoord`` is a ``vec4``, so the output did not compile or the
generator refused the program. :func:`widen_fragment_positions` declares the input with four components and takes the
declared ones at the start of the entry point::

    vec4 main(vec4 p_position @ gl_FragCoord) {
        vec2 p = p_position.xy;

A structure input with such a member gets a second structure, whose members are copied into the declared one.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_values import glsl_builtin_name
from .compute_entry_values import _unique
from .hub_types import call_name, type_from_node
from .nested_stage_interfaces import _stage_lookup
from .rewrite import clone
from .written_stage_inputs import _declared_names, _entries, _global_names, _walk

__all__ = ["widen_fragment_positions"]

# CrossGL carries the declared type, and SPIR-V output converts it itself.
_KEEPING = frozenset({"cgl", "crossgl", "vulkan", "spirv", "spir-v"})
_POSITIONS = frozenset({"gl_FragCoord", "gl_Position"})
_OUTPUTS = frozenset({"out", "inout"})


def widen_fragment_positions(program, target) -> None:
    """Declare the position inputs of the fragment entry points of ``program`` with four components, for ``target``."""
    if str(target or "").lower() in _KEEPING or not isinstance(program, A.ShaderNode):
        return
    used, widened = None, {}
    stage_of = _stage_lookup(program)
    for function, functions, structs in _entries(program):
        if stage_of(function) != "fragment" or not isinstance(
            function.body, A.BlockNode
        ):
            continue
        before = []
        for parameter in function.parameters or []:
            if {str(name).lower() for name in parameter.qualifiers or []} & _OUTPUTS:
                continue
            struct = structs.get(getattr(parameter.param_type, "name", None))
            narrow = _is_narrow(parameter, parameter.param_type)
            if not narrow and not (
                struct is not None
                and any(_is_narrow(m, m.member_type) for m in struct.members)
            ):
                continue
            if any(
                isinstance(node, A.FunctionCallNode)
                and call_name(node) == function.name
                for candidate in [function, *functions]
                for node in _walk(candidate.body)
            ):
                break
            if used is None:
                used = _global_names(program)
            names = used | _declared_names(function)
            name, declared = parameter.name, parameter.param_type
            if narrow:
                parameter.name = _unique(f"{name}_position", names)
                parameter.param_type = _vec4()
                before.append(
                    A.VariableNode(name, declared, _part(parameter.name, declared))
                )
                continue
            if struct.name not in widened:
                widened[struct.name] = _wide_structure(program, struct, used)
            parameter.name = _unique(f"{name}_interface", names)
            parameter.param_type = A.NamedType(widened[struct.name].name)
            before.append(A.VariableNode(name, declared))
            for member in struct.members:
                place = A.MemberAccessNode(A.IdentifierNode(name), member.name)
                value = A.MemberAccessNode(
                    A.IdentifierNode(parameter.name), member.name
                )
                if _is_narrow(member, member.member_type):
                    value = A.MemberAccessNode(value, _swizzle(member.member_type))
                before.append(A.ExpressionStatementNode(A.AssignmentNode(place, value)))
        function.body.statements[:0] = before
    _release_semantics(program, widened)


def _is_narrow(node, declared):
    value = type_from_node(declared)
    return (
        value is not None
        and value.kind == "f"
        and value.lanes in (2, 3)
        and any(glsl_builtin_name(a) in _POSITIONS for a in node.attributes or [])
    )


def _vec4():
    return A.VectorType(A.PrimitiveType("float"), 4)


def _swizzle(declared):
    return "xyz"[: type_from_node(declared).lanes]


def _part(name, declared):
    return A.MemberAccessNode(A.IdentifierNode(name), _swizzle(declared))


def _wide_structure(program, struct, used):
    wide = clone(struct)
    wide.name = _unique(f"{struct.name}Interface", used)
    for member in wide.members:
        if _is_narrow(member, member.member_type):
            member.member_type = _vec4()
    stages = getattr(program, "stages", None) or {}
    holders = [program.structs]
    holders += [
        getattr(stage, "local_structs", None) or []
        for stage in (stages.values() if isinstance(stages, dict) else stages)
    ]
    for holder in holders:
        for index, candidate in enumerate(holder):
            if candidate is struct:
                holder.insert(index + 1, wide)
                return wide
    raise AssertionError(f"structure {struct.name} is declared nowhere")


def _release_semantics(program, widened):
    """Remove the semantics of the structures that no entry point takes any more."""
    if not widened:
        return
    taken = {
        getattr(kind, "name", None)
        for function, _functions, _structs in _entries(program)
        for kind in [
            function.return_type,
            *(parameter.param_type for parameter in function.parameters or []),
        ]
    }
    for _function, _functions, structs in _entries(program):
        for name in set(widened) - taken:
            for member in getattr(structs.get(name), "members", None) or []:
                member.attributes = []
