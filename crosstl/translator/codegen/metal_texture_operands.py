"""MSL for the level-of-detail bias of a depth comparison (``semantics/texture_operands``), and one queried level.

``sample_compare`` takes ``bias(value)`` after the reference and before an offset (Metal Shading Language
specification, section 6.12). The comparison is written without its bias first, so the coordinate, offset and resource
checks stay those of the unbiased operation, and :func:`biased_sample_compare_text` adds the option to that call.

``textureQueryLod`` returns two levels, for which MSL has two methods, so it is written as a ``float2`` of both calls.
:func:`selected_level_text` keeps only the call whose level a program reads.
"""

from __future__ import annotations

from ..ast import FunctionCallNode
from ..semantics.hub_types import call_name
from ..semantics.texture_operands import COMPARE_BIAS, register_texture_operand_target
from .texture_lod_clamp import join_call_text, split_call_text

__all__ = ["biased_sample_compare_text", "selected_level_text"]

register_texture_operand_target(COMPARE_BIAS, "metal")


def biased_sample_compare_text(operation, text, bias):
    """The ``sample_compare`` call ``text`` of ``operation`` with ``bias``; other text, a refusal's, stays as it is."""
    parts = split_call_text(text)
    if parts is None or not parts[0].endswith(".sample_compare"):
        return text
    callee, arguments = parts
    end = len(arguments) - 1 if "Offset" in operation else len(arguments)
    arguments.insert(end, f"bias({bias})")
    return join_call_text(callee, arguments)


def selected_level_text(node, text, member):
    """The one call of ``text``, a ``textureQueryLod`` written for ``node``, that gives ``member``, or ``None``."""
    index = {"x": 0, "y": 1}.get(str(member))
    if (
        index is None
        or not isinstance(node, FunctionCallNode)
        or call_name(node) != "textureQueryLod"
    ):
        return None
    parts = split_call_text(text)
    if parts is None or parts[0] != "float2" or len(parts[1]) != 2:
        return None
    return parts[1][index]
