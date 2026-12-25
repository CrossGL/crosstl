"""Functions a program declares but another program defines (``@external float f(float x);``).

Metal compiles each source file on its own and links the functions of a library, so a translated file may call a
function that another translated file defines. The importer marks such a declaration ``@external``
(:mod:`crosstl.backend.Metal.external_functions`). Metal output declares the function and calls it. The other targets
compile one self-contained program, so a program that calls an external function is refused there.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declared_types import _nodes, entry_dropped_function_ids

__all__ = [
    "LINKING_TARGETS",
    "EXTERNAL_FUNCTION_ATTRIBUTE",
    "ExternalFunctionUnsupportedError",
    "is_external_function",
    "resolve_external_functions",
]

EXTERNAL_FUNCTION_ATTRIBUTE = "external"
LINKING_TARGETS = frozenset({"metal"})


class ExternalFunctionUnsupportedError(TranslationDiagnostic):
    """A function another program defines, for a target whose programs are complete."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.function_name = name
        super().__init__(
            f"function '{name}' is external: another program defines it, and the target's programs cannot call "
            "functions of other programs; name the source that defines it in the source option 'linked_sources'",
            target=target,
            code=f"{CODE_PREFIX}external-function-unsupported",
        )


def _is_external(attribute):
    return str(getattr(attribute, "name", "")).lower() == EXTERNAL_FUNCTION_ATTRIBUTE


def is_external_function(node):
    """Whether ``node`` is a function that another program defines."""
    return isinstance(node, A.FunctionNode) and any(
        map(_is_external, getattr(node, "attributes", None) or [])
    )


def resolve_external_functions(program, target, entry_point=None):
    """Leave external functions as plain declarations for a target that links them, and refuse them for others."""
    external = [
        node
        for node in getattr(program, "functions", None) or []
        if is_external_function(node)
    ]
    if not external:
        return
    if target.lower() not in LINKING_TARGETS:
        names = {node.name for node in external}
        dropped = entry_dropped_function_ids(program, entry_point)
        for node in _nodes(program, dropped):
            if isinstance(node, A.FunctionCallNode):
                callee = getattr(node, "function", None)
                name = getattr(callee, "name", callee)
                if name in names:
                    raise ExternalFunctionUnsupportedError(
                        target,
                        name,
                        source_location=getattr(node, "source_location", None),
                    )
    for node in external:
        node.attributes = [
            attribute for attribute in node.attributes if not _is_external(attribute)
        ]
