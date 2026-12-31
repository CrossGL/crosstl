"""HLSL entry-point parameters for the system values DXIL delivers only as ``uint``.

CrossGL types the vertex, instance, primitive and sample indices ``int``, as GLSL's ``gl_VertexID``,
``gl_InstanceID``, ``gl_PrimitiveID`` and ``gl_SampleID`` are, though a parameter carrying one may be ``uint`` (MSL's
``[[vertex_id]]`` imports as ``uint``). DXIL requires ``SV_VertexID``, ``SV_InstanceID``, ``SV_PrimitiveID`` and
``SV_SampleIndex`` to be ``uint``, and DXC's validator rejects an ``int`` entry-point parameter carrying one ("SV_VertexID
must be uint"). The sample index, the view index and the coverage mask are read with a DXIL operation that returns 32
bits, so a 16-bit parameter (MSL's ``ushort amp [[amplification_id]]``) fails too ("DXIL intrinsic overload must be
valid"), and so do the draw's base vertex and base instance. Vulkan takes no 16-bit vertex or instance index.

slangc takes ``int`` parameters, and no 16-bit ones for any of these values.

For HLSL and Slang targets :func:`deliver_unsigned_system_values` declares each such parameter of a stage entry point as a
``uint`` parameter with a fresh name and converts it into the original name once at the start of the entry point
(``int vid = int(vid_bits);``), so the body and the helpers it calls keep reading the type the source declares. An
index is never negative and fits the type the source gives it, so the conversion keeps its value.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_values import glsl_builtin_name

__all__ = ["TARGETS", "declared_names", "deliver_unsigned_system_values"]

TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_UNSIGNED = frozenset(
    {
        "gl_VertexID",
        "gl_VertexIndex",
        "gl_InstanceID",
        "gl_InstanceIndex",
        "gl_PrimitiveID",
        "gl_SampleID",
    }
)


_READ_BY_OPERATION = frozenset({"gl_SampleID", "gl_SampleMaskIn", "gl_ViewIndex"})
_DELIVERED_WIDE = _UNSIGNED | _READ_BY_OPERATION | {"gl_BaseVertex", "gl_BaseInstance"}
_SLANG = "slang"
_NARROW = frozenset({"int8", "uint8", "int16", "uint16", "short", "ushort"})


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values() if isinstance(stages, dict) else stages)


def _builtin(parameter):
    for attribute in getattr(parameter, "attributes", None) or []:
        name = glsl_builtin_name(attribute)
        if name is not None:
            return name
    return None


def _converted_type(parameter, target):
    """The type in which the body reads ``parameter`` when DXIL cannot deliver that type, or ``None``."""
    type_node, builtin = parameter.param_type, _builtin(parameter)
    if getattr(type_node, "generic_args", None):
        return None
    name = str(getattr(type_node, "name", type_node))
    if target == _SLANG:
        return name if name in _NARROW and builtin in _DELIVERED_WIDE else None
    if name == "int" and builtin in _UNSIGNED:
        return name
    return name if name in _NARROW and builtin in _DELIVERED_WIDE else None


def declared_names(function):
    """The names of the parameters and local variables of ``function``."""
    names = {
        getattr(parameter, "name", None) for parameter in function.parameters or []
    }
    stack = [getattr(function, "body", None)]
    while stack:
        node = stack.pop()
        if isinstance(node, A.VariableNode):
            names.add(node.name)
        if isinstance(node, A.ASTNode):
            stack.extend(
                value
                for key, value in vars(node).items()
                if key != "parent" and isinstance(value, A.ASTNode)
            )
            for value in vars(node).values():
                if isinstance(value, list):
                    stack.extend(item for item in value if isinstance(item, A.ASTNode))
    return names


def deliver_unsigned_system_values(program, target) -> int:
    """Declare the system-value parameters of ``program``'s entry points that DXIL or slangc delivers as ``uint`` so, in place."""
    target = str(target or "").lower()
    if target not in TARGETS and target != _SLANG:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    changed = 0
    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        body = getattr(entry, "body", None)
        if not isinstance(body, A.BlockNode):
            continue
        taken = None
        conversions = []
        for parameter in list(entry.parameters or []):
            declared = _converted_type(parameter, target)
            if declared is None:
                continue
            if taken is None:
                taken = declared_names(entry)
            raw, index = f"{parameter.name}_bits", 1
            while raw in taken:
                index += 1
                raw = f"{parameter.name}_bits{index}"
            taken.add(raw)
            conversions.append(
                A.VariableNode(
                    name=parameter.name,
                    var_type=A.PrimitiveType(declared),
                    initial_value=A.FunctionCallNode(
                        A.IdentifierNode(declared), [A.IdentifierNode(raw)]
                    ),
                )
            )
            parameter.name = raw
            # A base vertex may be negative, and SV_StartVertexLocation is int.
            signed = _builtin(parameter) == "gl_BaseVertex"
            parameter.param_type = A.PrimitiveType("int" if signed else "uint")
            changed += 1
        body.statements[0:0] = conversions
    return changed
