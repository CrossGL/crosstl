"""The number of samples of the render target and their positions, which HLSL and MSL ask functions for.

HLSL's ``GetRenderTargetSampleCount()`` and MSL's ``get_num_samples()`` return, in a pixel shader, what GLSL holds in
``gl_NumSamples``. CrossGL read from either keeps the call. :func:`lower_render_target_samples` turns the call into
``uint(gl_NumSamples)`` for a target that has no function of that name, and each generator then writes the variable,
or refuses it where the target has none.

MSL's ``get_sample_position(i)`` is the position of sample ``i`` in the pixel, from 0 to 1, and HLSL's
``GetRenderTargetSamplePosition(i)`` the same as an offset from the pixel's centre. Each becomes the other in its
language. For the sample that is being shaded, ``i`` being the entry point's ``gl_SampleID``, the position is
``gl_SamplePosition``, which GLSL and SPIR-V have too. They have no function for another sample and refuse the call.

A program that defines a function with one of these names keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["RENDER_TARGET_SAMPLE_CALLS", "lower_render_target_samples"]

_UNCHANGED = frozenset({"", "cgl", "crossgl"})
_DIRECTX = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_METAL = frozenset({"metal"})
_COUNTS = {
    "GetRenderTargetSampleCount": _DIRECTX | {"slang"},
    "get_num_samples": _METAL,
}
# Function -> (the targets that have it, what its result lacks to be a position from 0 to 1).
_POSITIONS = {
    "GetRenderTargetSamplePosition": (_DIRECTX, 0.5),
    "get_sample_position": (_METAL, 0.0),
}
_SAMPLE_INDICES = frozenset({"gl_sampleid", "sv_sampleindex"})
RENDER_TARGET_SAMPLE_CALLS = frozenset({*_COUNTS, *_POSITIONS})


def lower_render_target_samples(program, target) -> int:
    """Rewrite ``program``'s calls that ``target`` lacks; returns how many there were."""
    target = str(target or "").lower()
    if target in _UNCHANGED or not isinstance(program, A.ShaderNode):
        return 0
    functions = list(iter_functions(program))
    names = {name for name, targets in _COUNTS.items() if target not in targets}
    names |= {name for name, (has, _) in _POSITIONS.items() if target not in has}
    names -= {getattr(function, "name", None) for function in functions}
    if not names:
        return 0
    return _rewrite(program, names, target, frozenset())


def _rewrite(node, names, target, indices) -> int:
    changed = 0
    if isinstance(node, A.FunctionNode):
        indices = frozenset(
            parameter.name
            for parameter in node.parameters or []
            if any(
                str(getattr(attribute, "name", "")).lower() in _SAMPLE_INDICES
                for attribute in getattr(parameter, "attributes", None) or []
            )
        )
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        changed += _rewrite(child, names, target, indices)
        if isinstance(child, A.FunctionCallNode) and call_name(child) in names:
            value = _value(child, target, indices)
            if value is not None:
                set_child(node, field, key, value)
                changed += 1
    return changed


def _value(node, target, indices):
    name, arguments = call_name(node), list(getattr(node, "arguments", None) or [])
    if name in _COUNTS:
        if arguments:
            return None
        return call("uint", [A.IdentifierNode("gl_NumSamples")])
    if len(arguments) != 1:
        return None
    index, offset = arguments[0], _POSITIONS[name][1]
    if target in _DIRECTX:
        position = call("GetRenderTargetSamplePosition", [call("int", [index])])
        offset -= 0.5
    elif target in _METAL:
        position = call("get_sample_position", [call("uint", [index])])
    elif _is_sample_index(index, indices):
        position = A.IdentifierNode("gl_SamplePosition")
    else:
        return None
    if not offset:
        return position
    if isinstance(position, A.FunctionCallNode):
        position = call("vec2", [position])  # Gives every generator its type.
    amount = A.LiteralNode(abs(offset), A.PrimitiveType("float"))
    return A.BinaryOpNode(position, "-" if offset > 0 else "+", amount)


def _is_sample_index(node, indices):
    while (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) in {"int", "uint"}
        and len(node.arguments or []) == 1
    ):
        node = node.arguments[0]
    name = getattr(node, "name", None)
    return isinstance(node, A.IdentifierNode) and (
        name in indices or name == "gl_SampleID"
    )
