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

A generic definition is left out as well when a data member has a member type of a dependent type
(``typename Fragment<T, 8>::frag_type frags[N];``): CrossGL has no such types, and each materialized instance names the
type that its arguments give.
"""

from __future__ import annotations

import re
from typing import Any, Iterator

__all__ = ["is_unusable_nested_template_struct", "usable_structs"]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
_MEMBER_TYPE_RE = re.compile(r"(?P<owner>[A-Za-z_]\w*)\s*(?P<arguments><.*>)?\s*::")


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


def _has_dependent_member_type(struct: Any) -> bool:
    """Whether a data member of the template ``struct`` has a member type of a type that its arguments choose."""

    dependent = {
        name
        for _kind, name in getattr(struct, "template_parameters", None) or ()
        if name
    }
    if not dependent:
        return False
    for alias in getattr(struct, "type_aliases", None) or ():
        if dependent.intersection(_IDENTIFIER_RE.findall(str(alias.alias_type))):
            dependent.add(alias.name)
    for member in getattr(struct, "members", None) or ():
        named = _MEMBER_TYPE_RE.search(str(getattr(member, "vtype", "")))
        if named and dependent.intersection(_IDENTIFIER_RE.findall(named.group(0))):
            return True
    return False


def usable_structs(structs: list) -> list:
    """``structs`` without the generic definitions that CrossGL cannot write, and those that hold one of them."""

    left_out = {struct.name for struct in structs if _has_dependent_member_type(struct)}
    while left_out:
        more = {
            struct.name
            for struct in structs
            if struct.name not in left_out
            and getattr(struct, "template_parameters", None)
            and left_out.intersection(
                _identifiers(
                    [member.vtype for member in struct.members or () if member.vtype],
                    set(),
                )
            )
        }
        if not more:
            break
        left_out |= more
    return [struct for struct in structs if struct.name not in left_out]
