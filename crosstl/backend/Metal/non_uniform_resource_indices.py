"""Non-uniform indices into Metal arrays of textures and samplers.

MSL indexes an ``array<texture2d<float>, N>``, an ``array<sampler, N>`` or a texture array member of an argument
buffer with any integer expression, and the index may differ between the threads of a SIMD-group (MSL 4.0,
section 2.12 "Arrays and Structures"; argument buffers tier 2). CrossGL follows HLSL and GLSL instead: a resource
array index that is not marked ``NonUniformResourceIndex`` is assumed dynamically uniform, and the SPIR-V, HLSL and
GLSL generators drop the ``NonUniform`` decoration that a divergent index needs. The importer therefore marks every
index into an array of textures or samplers whose value is not known at compile time. The mark selects the same
element (``a[NonUniformResourceIndex(i)]`` is ``a[i]``) and is removed again for targets without a qualifier.
"""

from __future__ import annotations

import re

from .MetalAst import VariableNode

__all__ = ["is_resource_array_type", "mark_non_uniform_resource_index"]

NON_UNIFORM_INDEX_FUNCTION = "NonUniformResourceIndex"

_RESOURCE_ELEMENT = re.compile(r"(?:metal::)?(?:texture|depth|sampler)\w*\b")
_INTEGER_LITERAL = re.compile(r"\(?[+-]?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)[uUlL]*\)?")
_ELEMENT_QUALIFIERS = frozenset(
    {"const", "constant", "device", "thread", "threadgroup", "volatile"}
)
# Qualifiers whose objects hold a value fixed before the dispatch: program-scope ``constant`` variables and
# ``constexpr`` locals. An index read from one of them selects the same element in every thread.
_COMPILE_TIME_QUALIFIERS = frozenset({"constant", "constexpr"})


def _template_arguments(text: str, open_index: int) -> list[str] | None:
    """Split the template argument list that opens at ``text[open_index]``, or ``None`` when it is unbalanced."""
    depth = 0
    start = open_index + 1
    arguments = []
    for position in range(open_index, len(text)):
        character = text[position]
        if character in "<([":
            depth += 1
        elif character in ">)]":
            depth -= 1
            if depth == 0:
                arguments.append(text[start:position].strip())
                return arguments if not text[position + 1 :].strip() else None
        elif character == "," and depth == 1:
            arguments.append(text[start:position].strip())
            start = position + 1
    return None


def _array_element_type(type_name: str) -> str | None:
    """Return the element type of a Metal array type, or ``None`` when ``type_name`` is not an array."""
    text = " ".join(str(type_name or "").split())
    words = text.split(" ")
    while words and words[0] in _ELEMENT_QUALIFIERS:
        words.pop(0)
    text = " ".join(words).strip().rstrip("&").strip()
    for prefix in ("metal::array_ref<", "array_ref<", "metal::array<", "array<"):
        if text.startswith(prefix):
            arguments = _template_arguments(text, len(prefix) - 1)
            if not arguments:
                return None
            return arguments[0]
    if text.endswith("]") and "[" in text:
        return text[: text.rindex("[")].strip()
    return None


def is_resource_array_type(type_name: str) -> bool:
    """Whether ``type_name`` is an array whose elements are textures or samplers."""
    element = _array_element_type(type_name)
    if element is None:
        return False
    words = [word for word in element.split(" ") if word not in _ELEMENT_QUALIFIERS]
    return (
        bool(words)
        and _RESOURCE_ELEMENT.fullmatch(words[0].split("<", 1)[0]) is not None
    )


def _is_compile_time_index(converter, index) -> bool:
    if isinstance(index, (int, str)):
        return _INTEGER_LITERAL.fullmatch(str(index).strip()) is not None
    if isinstance(index, VariableNode):
        qualifiers = set(converter.expression_metal_type_qualifiers(index) or ())
        return bool(qualifiers & _COMPILE_TIME_QUALIFIERS)
    return False


def mark_non_uniform_resource_index(converter, array, index, index_text: str) -> str:
    """Return ``index_text``, marked non-uniform when ``array`` is a resource array and ``index`` may vary."""
    if _is_compile_time_index(converter, index):
        return index_text
    if not is_resource_array_type(converter.expression_metal_type(array)):
        return index_text
    return f"{NON_UNIFORM_INDEX_FUNCTION}({index_text})"
