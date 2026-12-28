"""Texture parameters of WGSL helpers that need no sampler beside them.

CrossGL's ``sampler2D`` stands for a texture with its sampler, so a WGSL helper takes the two as ``tex`` and
``tex_sampler``. A helper that reads the texture through a sampler of the program or through another parameter, or
only fetches texels, never names ``tex_sampler``. The caller would still have to declare and bind one, and WebGPU
allows 16 samplers in a stage. :func:`textures_without_sampler` finds those parameters.
"""

from __future__ import annotations

from ..ast import FunctionCallNode, FunctionNode, IdentifierNode
from ..semantics.rewrite import child_slots, get_child

__all__ = ["textures_without_sampler"]

# The calls that read a texture without a sampler.
_UNSAMPLED = frozenset(
    {
        "texelFetch",
        "texelFetchOffset",
        "textureSize",
        "textureQueryLevels",
        "textureSamples",
    }
)


def _uses(function, names):
    """``(name, call, index)`` for every mention of one of ``names``; ``call`` is ``None`` outside an argument."""
    pending = [(function.body, None, None)]
    while pending:
        node, call, index = pending.pop()
        if isinstance(node, list):
            pending.extend((item, None, None) for item in node)
            continue
        if isinstance(node, IdentifierNode):
            if node.name in names:
                yield node.name, call, index
            continue
        arguments = {}
        if isinstance(node, FunctionCallNode):
            arguments = {id(item): at for at, item in enumerate(node.arguments)}
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if child is not None:
                at = arguments.get(id(child))
                pending.append((child, None if at is None else node, at))


def textures_without_sampler(functions, is_texture, is_sampler, module_samplers):
    """The ids of the texture parameters of ``functions`` that need no sampler of their own.

    ``is_texture`` and ``is_sampler`` tell of a type what it declares; ``module_samplers`` names the program's samplers.
    """
    by_name = {}
    for function in functions:
        by_name.setdefault(function.name, []).append(function)
    needed, passed, candidates = set(), [], {}
    for function in functions:
        if not isinstance(function, FunctionNode) or function.body is None:
            continue
        textures = {p.name: p for p in function.parameters if is_texture(p.param_type)}
        samplers = {p.name for p in function.parameters if is_sampler(p.param_type)}
        if not textures:
            continue
        candidates.update((id(p), p) for p in textures.values())
        for name, call, index in _uses(function, set(textures)):
            own = id(textures[name])
            callee = getattr(getattr(call, "function", None), "name", None)
            others = by_name.get(callee)
            if others:
                for other in others:
                    if index < len(other.parameters):
                        passed.append((own, id(other.parameters[index])))
                continue
            second = call.arguments[1] if call and len(call.arguments) > 1 else None
            sampler = second.name if isinstance(second, IdentifierNode) else None
            sampled = sampler in samplers or (
                sampler in module_samplers and sampler not in textures
            )
            if index != 0 or not (sampled or callee in _UNSAMPLED):
                needed.add(own)
    # A parameter that takes an element of an array or a member keeps the sampler that belongs to that binding.
    for function in functions:
        for node in function.walk() if function.body is not None else ():
            if not isinstance(node, FunctionCallNode):
                continue
            for other in by_name.get(getattr(node.function, "name", None), ()):
                for argument, parameter in zip(node.arguments, other.parameters):
                    if not isinstance(argument, IdentifierNode):
                        needed.add(id(parameter))
    while True:
        added = {own for own, other in passed if other in needed} - needed
        if not added:
            return {key for key in candidates if key not in needed}
        needed |= added
