"""The number of samples of the render target, which HLSL and MSL ask a function for.

HLSL's ``GetRenderTargetSampleCount()`` and MSL's ``get_num_samples()`` return, in a pixel shader, what GLSL holds in
``gl_NumSamples``. CrossGL read from either keeps the call. :func:`lower_render_target_samples` turns the call into
``uint(gl_NumSamples)`` for a target that has no function of that name, and each generator then writes the variable,
or refuses it where the target has none.

A program that defines a function with one of these names keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["RENDER_TARGET_SAMPLE_CALLS", "lower_render_target_samples"]

_UNCHANGED = frozenset({"", "cgl", "crossgl"})
# Function -> the targets that have it.
_NATIVE = {
    "GetRenderTargetSampleCount": frozenset(
        {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang"}
    ),
    "get_num_samples": frozenset({"metal"}),
}
RENDER_TARGET_SAMPLE_CALLS = frozenset(_NATIVE)


def lower_render_target_samples(program, target) -> int:
    """Read ``gl_NumSamples`` for ``program``'s calls that ``target`` lacks; returns how many there were."""
    target = str(target or "").lower()
    if target in _UNCHANGED or not isinstance(program, A.ShaderNode):
        return 0
    names = {name for name, targets in _NATIVE.items() if target not in targets}
    names -= {getattr(function, "name", None) for function in iter_functions(program)}
    return _rewrite(program, names)


def _rewrite(node, names) -> int:
    changed = 0
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        changed += _rewrite(child, names)
        if (
            isinstance(child, A.FunctionCallNode)
            and call_name(child) in names
            and not getattr(child, "arguments", None)
        ):
            count = call("uint", [A.IdentifierNode("gl_NumSamples")])
            set_child(node, field, key, count)
            changed += 1
    return changed
