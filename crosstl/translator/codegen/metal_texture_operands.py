"""MSL for the level-of-detail bias of a depth comparison (``semantics/texture_operands``), and one queried value.

``sample_compare`` takes ``bias(value)`` after the reference and before an offset (Metal Shading Language
specification, section 6.12). The comparison is written without its bias first, so the coordinate, offset and resource
checks stay those of the unbiased operation, and :func:`biased_sample_compare_text` adds the option to that call.

``textureQueryLod`` returns two levels, for which MSL has two methods, so it is written as a ``float2`` of both calls.
:func:`selected_query_text` keeps only the call whose level a program reads. It does the same for one component of
``textureSize``, an ``int2`` or ``int3`` of MSL's calls. Those return ``uint``, and :func:`unsigned_query_text` drops
the conversion to ``int`` where a program wants the unsigned number.
"""

from __future__ import annotations

from ..ast import FunctionCallNode, MemberAccessNode
from ..semantics.hub_types import call_name
from ..semantics.texture_operands import COMPARE_BIAS, register_texture_operand_target
from .texture_lod_clamp import join_call_text, split_call_text

__all__ = ["biased_sample_compare_text", "selected_query_text", "unsigned_query_text"]

_SIZES = frozenset({"textureSize", "imageSize"})
_COUNTS = _SIZES | {"textureQueryLevels", "textureSamples", "imageSamples"}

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


def selected_query_text(node, text, member):
    """The one call of ``text``, a level or size query written for ``node``, that gives ``member``, or ``None``."""
    index = {"x": 0, "y": 1, "z": 2}.get(str(member))
    if index is None or not isinstance(node, FunctionCallNode):
        return None
    parts = split_call_text(text)
    if parts is None or index >= len(parts[1]):
        return None
    callee, arguments = parts
    if call_name(node) == "textureQueryLod":
        return arguments[index] if callee == "float2" and len(arguments) == 2 else None
    if call_name(node) in _SIZES and callee == f"int{len(arguments)}":
        return f"int({arguments[index]})"
    return None


def unsigned_query_text(node, text):
    """``text``, written for the call ``node``, without the ``int`` of ``uint(int(size))``."""
    if call_name(node) != "uint" or len(node.arguments or []) != 1:
        return text
    query = node.arguments[0]
    if isinstance(query, MemberAccessNode):
        query = query.object_expr
    if not isinstance(query, FunctionCallNode) or call_name(query) not in _COUNTS:
        return text
    outer = split_call_text(text)
    if outer is None or outer[0] != "uint" or len(outer[1]) != 1:
        return text
    inner = split_call_text(outer[1][0])
    if inner is None or inner[0] != "int" or len(inner[1]) != 1:
        return text
    return inner[1][0]
