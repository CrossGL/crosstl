"""Structs nested in a class template that depend on its template parameters.

A nested struct can depend on the parameters of the template that declares it::

    template <typename T, short alignment, short count>
    struct Loader {
        struct alignas(alignment * sizeof(T)) Block { uint8_t bytes[sizeof(T) * count]; };
        void load() const thread { ... *((device Block*)src) ... }
    };

``Loader<float, 1, 8>`` and ``Loader<half, 1, 4>`` each have a ``Block`` of their own ([temp.mem.class]/1), and each
materialized instance carries it. The generic definition that remains has no size or alignment for ``Block``, and
CrossGL has no generic struct inside a generic struct, so written out on its own the struct named parameters that
nothing declares. Its only users are the member functions, which the generic definition does not carry either, so it is
left out. A nested struct that is the type of a member stays, and the program is refused as before.
"""

from __future__ import annotations

import re
from typing import Any, Iterator

__all__ = ["is_unusable_nested_template_struct"]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")


def _identifiers(value: Any, seen: set[int]) -> Iterator[str]:
    """The identifiers in every text that ``value``, a syntax tree or a part of one, holds."""

    if isinstance(value, str):
        yield from _IDENTIFIER_RE.findall(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _identifiers(item, seen)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _identifiers(item, seen)
    elif hasattr(value, "__dict__") and id(value) not in seen:
        seen.add(id(value))
        for name, item in vars(value).items():
            if name != "source_location":
                yield from _identifiers(item, seen)


def is_unusable_nested_template_struct(owner: Any, nested: Any) -> bool:
    """Whether ``nested`` depends on a template parameter of ``owner`` and no data member of ``owner`` has its type."""

    parameters = {
        name
        for _kind, name in getattr(owner, "template_parameters", None) or ()
        if name
    }
    if not parameters:
        return False
    declaration = [
        getattr(nested, "members", None),
        getattr(nested, "alignas", None),
    ]
    if not parameters.intersection(_identifiers(declaration, set())):
        return False
    names = {nested.name, getattr(nested, "nested_original_name", nested.name)}
    others = [
        *(getattr(owner, "members", None) or ()),
        *(
            getattr(other, "members", None)
            for other in getattr(owner, "nested_structs", None) or ()
            if other is not nested
        ),
    ]
    return names.isdisjoint(_identifiers(others, set()))
