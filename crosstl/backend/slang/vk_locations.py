"""Slang's ``[[vk::location(N)]]`` and ``[[vk::index(N)]]`` on stage inputs and outputs.

slangc's SPIR-V places a varying at ``Location N`` whatever its semantic says, so a reader that dropped the attribute
moved the varying in every target that has locations. A user semantic keeps its name and gains ``@location(N)``, as
in the HLSL reader (``crosstl/backend/DirectX/vk_locations.py``). ``[[vk::index(1)]]`` marks the second colour of
dual-source blending, which Direct3D calls ``SV_Target1``: it becomes ``@location(N) @index(1)`` in place of the
semantic.
"""

from __future__ import annotations

import re

from ..import_refusals import SlangImportRefused

__all__ = ["placed_semantic"]

_RENDER_TARGET = re.compile(r"sv_target(\d*)", re.IGNORECASE)


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        arguments = attribute.get("arguments") or []
        if str(attribute.get("name", "")).lower() == name and arguments:
            text = str(arguments[0]).strip()
            if not re.fullmatch(r"\d+[uU]?", text):
                raise SlangImportRefused(
                    [
                        f"[[{name}({text})]] on '{getattr(node, 'name', '')}' needs a non-negative integer literal"
                    ]
                )
            return int(text.rstrip("uU"))
    return None


def placed_semantic(node, mapped):
    """The CrossGL semantic ``mapped`` of a struct member or parameter with its explicit location, if it has one."""
    location = _attribute(node, "vk::location")
    if location is None:
        return mapped
    semantic = str(getattr(node, "semantic", None) or "").strip()
    source = _attribute(node, "vk::index")
    if source:
        return f"@location({location}) @index({source})"
    target = _RENDER_TARGET.fullmatch(semantic)
    if target is not None and int(target.group(1) or 0) != location:
        raise SlangImportRefused(
            [
                f"[[vk::location({location})]] on '{getattr(node, 'name', '')}' with semantic {semantic} names another "
                "attachment in Vulkan than in Direct3D, and a CrossGL output names one"
            ]
        )
    if semantic.lower().startswith("sv_"):
        return mapped
    return " ".join(part for part in (mapped, f"@location({location})") if part)
