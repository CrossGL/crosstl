"""The namespace in which the body of a lowered member function looks its names up.

A specialization of a class template and the free functions of its members stand at global scope, whatever namespace
the template was written in::

    namespace lib {
    template <typename T> void fill(thread Tile<T>& tile) { ... }
    template <typename T> struct Block { Tile<T> tile; void run() { fill(tile); } };
    }

``fill`` in ``Block_float__run`` is still ``lib::fill``: an unqualified name in a member function is looked up in the
namespaces around its class ([basic.lookup.unqual]/8), not around the place where the translator wrote its body.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable


def with_lowered_member_namespaces(
    preprocessor: Any, visibility: Any, functions: Iterable[Any]
) -> Any:
    """``visibility`` in which the lowered members among ``functions`` lie in the namespace of their class."""
    namespaces = {
        name: namespace
        for name, namespace in (
            preprocessor._materialized_struct_specialization_namespaces.items()
        )
        if namespace
    }
    if not namespaces:
        return visibility
    spans = []
    for function in functions:
        # `Tile_float_2__load`: the names of a specialization and of a member may hold `__` themselves.
        parts = function.name.split("__")
        for length in range(len(parts) - 1, 0, -1):
            namespace = namespaces.get("__".join(parts[:length]))
            if namespace is not None:
                spans.append((*function.span, namespace))
                break
    if not spans:
        return visibility
    return dataclasses.replace(
        visibility, namespace_spans=(*visibility.namespace_spans, *spans)
    )
