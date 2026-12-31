"""Numeric uniforms with a binding of their own, as constant buffers.

``@group(1) @binding(3) var<uniform> scale: f32;`` in WGSL and rust-gpu's ``#[spirv(uniform, descriptor_set = 1,
binding = 3)] scale: &f32`` each name a buffer that the host binds at that place. CrossGL keeps them as
``uniform float scale @ set(1) @ binding(3)``. The SPIR-V and Slang generators collect ``uniform`` values into one
block of all default uniforms, as GLSL and Slang do for a uniform without a place, which lost the set and the binding.

:func:`declare_bound_uniform_values` makes each such value the only member of a constant buffer with its place, for
SPIR-V and Slang. The other generators bind the value itself.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.hlsl_entry_arguments import mark_stage_declaration

__all__ = ["declare_bound_uniform_values"]

_TARGETS = frozenset({"vulkan", "spirv", "slang"})
_PLACES = frozenset({"binding", "vk_binding"})


def _is_numeric(declared):
    while isinstance(declared, A.ArrayType) and declared.size is not None:
        declared = declared.element_type
    return isinstance(declared, (A.PrimitiveType, A.VectorType, A.MatrixType))


def _is_bound_value(node):
    qualifiers = {str(name).lower() for name in getattr(node, "qualifiers", None) or []}
    places = {str(attribute.name).lower() for attribute in node.attributes or []}
    return (
        isinstance(node, A.VariableNode)
        and "uniform" in qualifiers
        and bool(places & _PLACES)
        and _is_numeric(node.var_type)
    )


def _unused(name, taken):
    while name in taken:
        name += "_"
    taken.add(name)
    return name


def declare_bound_uniform_values(program, target) -> int:
    """Rewrite ``program`` in place for ``target``; return how many uniforms became constant buffers."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    stages = [None, *program.stages.values()]
    scopes = [program.global_variables]
    scopes += [stage.local_variables for stage in stages[1:]]
    found = [
        (stage, scope, node)
        for stage, scope in zip(stages, scopes)
        for node in scope or []
        if _is_bound_value(node)
    ]
    names = [node.name for _stage, _scope, node in found]
    blocks = list(getattr(program, "cbuffers", None) or [])
    taken = {node.name for scope in scopes for node in scope or []}
    taken |= {node.name for node in [*program.structs, *program.functions, *blocks]}
    count = 0
    for stage, scope, node in found:
        if names.count(node.name) > 1:
            # Two stages that bind one name differently have no common constant buffer member.
            continue
        block = A.StructNode(
            _unused(f"{node.name}_block", taken),
            [A.StructMemberNode(node.name, node.var_type)],
            attributes=list(node.attributes),
        )
        block.is_cbuffer = True
        block.source_location = node.source_location
        block.annotations.update(node.annotations or {})
        if stage is not None:
            mark_stage_declaration(block, stage)
        scope[:] = [other for other in scope if other is not node]
        blocks.append(block)
        count += 1
    if count:
        program.cbuffers = blocks
    return count
