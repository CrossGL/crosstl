"""Which push-constant blocks each stage of a program reads.

A stage statically uses at most one push-constant block (VUID-StandaloneSpirv-OpEntryPoint-06674), but two stages may
each have their own, as the vertex and fragment entry points of a WGSL module often do.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .stage_varyings import slots, stages

__all__ = ["stages_share_no_push_constants"]


def _push_constant_names(program):
    """``{name: block}`` for every name through which a push-constant block of ``program`` is read."""
    names = {}
    for block in [
        *(getattr(program, "cbuffers", None) or []),
        *(getattr(program, "global_variables", None) or []),
    ]:
        if not any(
            str(getattr(attribute, "name", "")).lower() == "push_constant"
            for attribute in getattr(block, "attributes", None) or []
        ):
            continue
        names[block.name] = block.name
        for member in getattr(block, "members", None) or []:
            names[member.name] = block.name
    return names


def stages_share_no_push_constants(program) -> bool:
    """Whether no stage of ``program`` reads two of its push-constant blocks."""
    names = _push_constant_names(program)
    if len(set(names.values())) < 2:
        return True
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
    for stage in stages(program):
        pending = [stage.entry_point, *(getattr(stage, "local_functions", None) or [])]
        seen, used = set(), set()
        while pending:
            function = pending.pop()
            if function is None or id(function) in seen:
                continue
            seen.add(id(function))
            for _parent, _field, _key, node in slots(function):
                name = getattr(node, "name", None)
                if isinstance(node, A.IdentifierNode) and name in names:
                    used.add(names[name])
                if isinstance(node, A.IdentifierNode):
                    pending.extend(functions.get(name, ()))
        if len(used) > 1:
            return False
    return True
