"""HLSL's ``[WaveSize(...)]`` for targets that cannot state the requirement on the entry point.

``[WaveSize(n)]`` runs a compute shader with waves of exactly ``n`` lanes, and ``[WaveSize(min, max, preferred)]``
with a size in a range (HLSL Shader Model 6.6 and 6.8). SPIR-V has no execution mode for it: a Vulkan host sets the
size when it creates the pipeline (``VK_EXT_subgroup_size_control``). Slang has the one-argument attribute, and slangc
2026.20 reads ``[WaveSize(8, 64)]`` as ``[WaveSize(8)]``.

:func:`lower_required_wave_sizes` replaces the attribute with a check at the start of the entry point, the guard that
GLSL output writes: an invocation that runs with another wave size returns before it does anything, so a host that
does not ask for the right size gets no output instead of results computed over the wrong lanes.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["lower_required_wave_sizes"]

# Target -> the numbers of arguments the target cannot state.
_CHECKED_FORMS = {"vulkan": (1, 2, 3), "spirv": (1, 2, 3), "slang": (2, 3)}


def _literal(argument):
    value = getattr(argument, "value", argument)
    if isinstance(value, bool):
        return None
    try:
        return int(str(value).rstrip("uU"), 0)
    except ValueError:
        return None


def _compare(operator, size):
    return A.BinaryOpNode(
        A.WaveOpNode("WaveGetLaneCount", []),
        operator,
        A.LiteralNode(size, A.PrimitiveType("uint")),
    )


def _wrong_size(sizes):
    if len(sizes) == 1:
        return _compare("!=", sizes[0])
    # The third size is the preferred one, which a driver may ignore.
    return A.BinaryOpNode(_compare("<", sizes[0]), "||", _compare(">", sizes[1]))


def lower_required_wave_sizes(program, target) -> None:
    """Write the ``WaveSize`` attributes that ``target`` cannot state as checks of the running wave size."""
    forms = _CHECKED_FORMS.get(str(target or "").lower())
    if forms is None or not isinstance(program, A.ShaderNode):
        return
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        entry = getattr(stage, "entry_point", None)
        body = getattr(entry, "body", None)
        for attribute in list(getattr(entry, "attributes", None) or []):
            if str(getattr(attribute, "name", "")).lower() != "wavesize":
                continue
            sizes = [_literal(a) for a in getattr(attribute, "arguments", None) or []]
            if len(sizes) not in forms or None in sizes or body is None:
                continue
            entry.attributes.remove(attribute)
            body.statements.insert(
                0,
                A.IfNode(_wrong_size(sizes), A.BlockNode([A.ReturnNode(None)])),
            )
