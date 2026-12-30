"""Functions that are no shader stage and that the host still finds by name.

Metal marks them ``[[visible]]`` (called through a function table or linked into a pipeline) and ``[[stitchable]]``
(joined into a graph, and SwiftUI's and Core Image's shaders). The other targets have no such mark: HLSL and Slang
output took it for a semantic, ``half4 tint(...) : stitchable``.
"""

from __future__ import annotations

from .hub_types import iter_functions

__all__ = [
    "HOST_FUNCTION_ATTRIBUTES",
    "drop_host_function_attributes",
    "is_host_function",
]

HOST_FUNCTION_ATTRIBUTES = frozenset({"stitchable", "visible"})


def is_host_function(function) -> bool:
    """Whether Metal's host finds ``function`` by its name, so that it is used although no code may call it."""
    return any(_is_host_mark(a) for a in getattr(function, "attributes", None) or [])


def _is_host_mark(attribute):
    return str(getattr(attribute, "name", "")).lower() in HOST_FUNCTION_ATTRIBUTES


def drop_host_function_attributes(program, target) -> None:
    """Remove Metal's marks from the functions of ``program`` unless ``target`` is Metal."""
    if str(target or "").lower() == "metal":
        return
    for function in iter_functions(program):
        attributes = getattr(function, "attributes", None) or []
        kept = [attribute for attribute in attributes if not _is_host_mark(attribute)]
        if len(kept) != len(attributes):
            function.attributes = kept
