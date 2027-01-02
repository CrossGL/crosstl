"""Functions that are no shader stage and that the host still finds by name.

Metal marks them ``[[visible]]`` (called through a function table or linked into a pipeline) and ``[[stitchable]]``
(joined into a graph, and SwiftUI's and Core Image's shaders). The other targets have no such mark: HLSL and Slang
output took it for a semantic, ``half4 tint(...) : stitchable``.
"""

from __future__ import annotations

from .hub_types import iter_functions

__all__ = ["HOST_FUNCTION_ATTRIBUTES", "drop_host_function_attributes"]

HOST_FUNCTION_ATTRIBUTES = frozenset({"stitchable", "visible"})


def drop_host_function_attributes(program, target) -> None:
    """Remove Metal's marks from the functions of ``program`` unless ``target`` is Metal."""
    if str(target or "").lower() == "metal":
        return
    for function in iter_functions(program):
        attributes = getattr(function, "attributes", None) or []
        kept = [
            attribute
            for attribute in attributes
            if str(getattr(attribute, "name", "")).lower()
            not in HOST_FUNCTION_ATTRIBUTES
        ]
        if len(kept) != len(attributes):
            function.attributes = kept
