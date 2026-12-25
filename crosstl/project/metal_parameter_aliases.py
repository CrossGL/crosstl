"""Type aliases in the parameters of a Metal function template, resolved before a call is matched to it.

``typedef half xhalf; template <typename Lights> xhalf3 shade(xhalf occlusion, Lights lights)`` takes a ``float`` for
``occlusion``, since ``xhalf`` is a ``half`` and the numbers convert. Matching compares the names of types, so
:func:`resolved_parameter_type` first writes a parameter's type without the aliases of the file. A type that depends on
a template parameter is what the match deduces, and stays as it is. An argument whose own type is
written with an alias, as in ``texture2d<xhalf>``, matches in either form (:func:`argument_type_forms`).

The access of a texture type has a default (MSL 4.0 section 2.9): ``depth2d<float>`` and
``depth2d<float, access::sample>`` are one type, and :func:`texture_arguments` writes both the long way.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

__all__ = ["argument_type_forms", "resolved_parameter_type", "texture_arguments"]

_NAME = re.compile(r"[A-Za-z_]\w*")
_TEXTURE = re.compile(
    r"(?:metal::)?(?:texture1d|(?:texture|depth)(?:2d|cube)|texture3d)(?:_array)?|"
    r"(?:metal::)?(?P<read>(?:texture|depth)2d_ms(?:_array)?|texture_buffer)"
)


def texture_arguments(base: str, arguments: Sequence[str]) -> list[str]:
    """``arguments`` of the texture type ``base`` with its default access, and those of any other type unchanged."""
    match = _TEXTURE.fullmatch(base)
    if match is None or len(arguments) != 1:
        return list(arguments)
    return [*arguments, "access::read" if match["read"] else "access::sample"]


def resolved_parameter_type(
    preprocessor: Any,
    declared_type: str,
    template: Any,
    template_parameters: Iterable[str],
    alias_contexts: Sequence[tuple[Mapping[str, Sequence[Any]], int, str]],
) -> str:
    """``declared_type`` of a parameter of ``template`` with the aliases resolved that its declaration sees."""
    if not alias_contexts:
        return declared_type
    aliases = alias_contexts[-1][0]
    names = set(_NAME.findall(declared_type))
    if names.isdisjoint(aliases) or not names.isdisjoint(template_parameters):
        return declared_type
    resolved = preprocessor._canonicalize_type_aliases_at(
        declared_type, aliases, int(template.span[0])
    )
    return resolved or declared_type


def argument_type_forms(
    preprocessor: Any,
    actual_type: str,
    alias_contexts: Sequence[tuple[Mapping[str, Sequence[Any]], int, str]],
) -> Iterator[str]:
    """``actual_type`` of a call's argument, then the same type without the aliases that the call sees."""
    yield actual_type
    resolved = actual_type
    for aliases, position, _source in alias_contexts:
        if not set(_NAME.findall(resolved)).isdisjoint(aliases):
            resolved = (
                preprocessor._canonicalize_type_aliases_at(resolved, aliases, position)
                or resolved
            )
    if resolved != actual_type:
        yield resolved
