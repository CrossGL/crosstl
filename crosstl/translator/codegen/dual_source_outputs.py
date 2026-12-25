"""Fragment outputs of dual-source blending: two colours at one location.

GLSL's ``layout(location = 0, index = 1)`` (GLSL 4.60 section 4.4.2) gives the blender a second colour for attachment
0. CrossGL keeps it as ``@location(0) @index(1)``. WGSL writes ``@location(0) @blend_src(1)`` in a module with
``enable dual_source_blending;`` and wants ``@blend_src(0)`` on the first colour; Slang writes the semantic
``SV_Target1`` with ``[[vk::location(0)]] [[vk::index(1)]]``.
"""

from __future__ import annotations

from .. import ast as A

__all__ = [
    "DUAL_SOURCE_ENABLE_DIRECTIVE",
    "blend_source",
    "declares_second_source",
]

DUAL_SOURCE_ENABLE_DIRECTIVE = "enable dual_source_blending;"


def blend_source(attributes) -> int:
    """The number of the blend source an output's ``@index`` attribute names, 0 without one."""
    for attribute in attributes or []:
        arguments = getattr(attribute, "arguments", None) or []
        if str(getattr(attribute, "name", "")).lower() == "index" and arguments:
            return int(getattr(arguments[0], "value", arguments[0]))
    return 0


def declares_second_source(program) -> bool:
    """Whether a fragment output of ``program`` is the second source of its attachment."""
    return any(
        isinstance(node, (A.StructMemberNode, A.VariableNode, A.FunctionNode))
        and blend_source(node.attributes) == 1
        for node in program.walk()
    )
