"""One copy of a function for each kind of texture its callers pass, for targets that tell depth from colour textures.

Metal's ``depth2d`` and WGSL's ``texture_depth_2d`` are the only types with depth comparisons, and no parameter takes
them and a colour texture. A function that merely samples its texture may be given both, a shadow map in one call
and a picture in the next: the calls with a depth texture then go to a copy, whose parameter becomes the depth type.
"""

from __future__ import annotations

from copy import deepcopy

from ..ast import IdentifierNode

__all__ = ["copy_function_of_mixed_textures", "has_mixed_textures"]


def _kinds(lowering, texture, seen=()):
    """Which of depth (``True``) and colour the textures are that ``texture`` stands for."""
    if texture.is_root:
        return {texture.is_shadow_type or lowering.compares(texture)}
    if id(texture) in seen:
        return set()
    found = {True} if lowering.compares(texture) or texture.is_shadow_type else set()
    for argument in texture.arguments:
        found |= _kinds(lowering, argument, (*seen, id(texture)))
    return found


def _mixed_parameters(lowering):
    for function in lowering.functions:
        scope = lowering.scopes[id(function)]
        for index, parameter in enumerate(function.parameters or []):
            texture = scope.get(getattr(parameter, "name", None))
            if texture is None or texture.is_root or texture.kind != "texture":
                continue
            if len(_kinds(lowering, texture)) > 1:
                yield function, index


def has_mixed_textures(lowering) -> bool:
    return next(_mixed_parameters(lowering), None) is not None


def _list_of(ast, function):
    """The list of ``ast`` that declares ``function``."""
    lists = [ast.functions or []]
    lists += [s.local_functions or [] for s in getattr(ast, "stages", {}).values()]
    for functions in lists:
        if any(item is function for item in functions):
            return functions
    return None


def copy_function_of_mixed_textures(lowering) -> bool:
    """Give the calls that pass a depth texture to one parameter a copy of the function; ``False`` when none is left."""
    for function, index in _mixed_parameters(lowering):
        calls = lowering.calls_to(function)
        container = _list_of(lowering.ast, function)
        if not calls or container is None:
            continue
        passed = [
            _kinds(lowering, lowering.resolve(caller, call.args[index])[0])
            for caller, call in calls
        ]
        if any(len(kinds) != 1 for kinds in passed):
            # The callers' own parameters are told apart first.
            continue
        lowering.collect_taken_names()
        name = f"{function.name}_depth"
        while name in lowering.taken_names:
            name += "_"
        copy = deepcopy(function)
        copy.name = name
        at = next(i for i, item in enumerate(container) if item is function)
        container.insert(at + 1, copy)
        for (_caller, call), kinds in zip(calls, passed):
            if kinds == {True}:
                call.function = call.name = IdentifierNode(name)
        return True
    return False
