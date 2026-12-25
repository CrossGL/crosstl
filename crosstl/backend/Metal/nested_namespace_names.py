"""Struct templates and structures that a program names with different qualifiers.

In ::

    namespace lib {
    namespace detail { template <typename T> struct Math { using type = T; }; }
    template <typename T> using math_t = typename detail::Math<T>::type;
    }

``math_t<float>`` used outside ``lib`` expands to ``detail::Math<float>::type``, a name that lookup finds from inside
``lib`` only. The same spelling is right at global scope after ``using namespace lib`` ([basic.lookup.qual]). The
source is valid, so a name that no enclosing scope declares names the one template whose qualified name ends with it.
Two such templates leave the name undecided.

A template argument has the same freedom: ``Sampler<float, rng::Source>`` and ``Sampler<float, Source>`` are one type
where both name the structure ``rng::Source``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "names_only_struct_template",
    "qualified_names",
    "with_plain_structure_names",
]

_QUALIFIED_RE = re.compile(r"\s*(?:::\s*)?((?:[A-Za-z_]\w*\s*::\s*)+)([A-Za-z_]\w*)\s*")


def names_only_struct_template(
    preprocessor: Any, code: str, reference: str, expected_name: str
) -> bool:
    """Whether ``reference``, such as ``detail::Math``, can only mean the struct template ``expected_name``."""

    if reference.startswith("::") or not expected_name.endswith(f"::{reference}"):
        return False
    name = reference.rpartition("::")[2]
    declared = {
        f"{template.namespace}::{template.name}"
        for template in preprocessor._find_template_structs(code)
        if template.name == name
    }
    return {
        candidate for candidate in declared if candidate.endswith(f"::{reference}")
    } == {expected_name}


def qualified_names(
    preprocessor: Any, structs: Iterable[Any], namespace_spans: Sequence[Any]
) -> dict[str, set[str]]:
    """``{name: qualified names}`` of ``structs``."""

    names: dict[str, set[str]] = {}
    for struct in structs:
        namespace = preprocessor._namespace_at(namespace_spans, struct.span[0])
        qualified = f"{namespace}::{struct.name}" if namespace else struct.name
        names.setdefault(struct.name, set()).add(qualified)
    return names


def with_plain_structure_names(
    arguments: Sequence[str], structures: Mapping[str, set[str]]
) -> list[str]:
    """``arguments`` with ``rng::Source`` spelled ``Source`` where the program has one structure of that name."""

    plain = []
    for argument in arguments:
        match = _QUALIFIED_RE.fullmatch(argument)
        declared = structures.get(match.group(2), set()) if match is not None else set()
        if len(declared) == 1:
            reference = re.sub(r"\s+", "", argument).removeprefix("::")
            if f"::{next(iter(declared))}".endswith(f"::{reference}"):
                argument = match.group(2)
        plain.append(argument)
    return plain
