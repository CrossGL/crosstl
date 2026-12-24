"""CrossGL import of the layout argument of Slang's structured buffers.

``RWStructuredBuffer<T, L>`` names the rules its elements are laid out by (slangc 2026.20). ``ScalarDataLayout``
aligns every vector to its scalar, as an HLSL structured buffer does, so the buffer is marked
``@buffer_layout(hlsl_structured)`` as the HLSL importer marks it. ``DefaultDataLayout`` and ``Std430DataLayout``
give the std430 layout of an unmarked CrossGL buffer. CrossGL has no storage buffer with another layout.

:func:`import_structured_buffer_layouts` removes the argument from each declaration before the importer reads any
type; without that, the layout was read as a second element type that no target declares.
"""

from __future__ import annotations

import re

from ..common_ast import AssignmentNode, VariableNode

__all__ = ["has_scalar_elements", "import_structured_buffer_layouts"]

_LAYOUT_ARGUMENT = re.compile(
    r"^(?P<buffer>\s*\w*StructuredBuffer\s*<.*\S)\s*,\s*(?P<layout>\w+DataLayout)\s*>(?P<arrays>[^<>]*)$"
)
_STD430_LAYOUTS = frozenset({"DefaultDataLayout", "Std430DataLayout"})
_MARK = "slang_scalar_buffer_elements"


def _import_declaration(declaration, problems):
    if not isinstance(declaration, VariableNode):
        return
    match = _LAYOUT_ARGUMENT.match(str(getattr(declaration, "vtype", None) or ""))
    if match is None:
        return
    layout = match.group("layout")
    if layout == "ScalarDataLayout":
        setattr(declaration, _MARK, True)
    elif layout not in _STD430_LAYOUTS:
        problems.append(
            f"structured buffer '{declaration.name}' has the layout '{layout}'; CrossGL storage buffers have "
            "the layout of ScalarDataLayout, Std430DataLayout or DefaultDataLayout"
        )
        return
    declaration.vtype = f"{match.group('buffer')}>{match.group('arrays')}"


def import_structured_buffer_layouts(ast, functions=()):
    """Remove the layout argument of each structured buffer in ``ast`` and mark those with scalar elements.

    Returns the problems of the declarations whose layout CrossGL cannot express.
    """
    problems = []
    declarations = list(getattr(ast, "global_vars", []) or [])
    declarations += [
        getattr(export, "item", None) for export in getattr(ast, "exports", []) or []
    ]
    for function in functions:
        declarations += getattr(function, "params", []) or []
    for node in declarations:
        _import_declaration(
            node.left if isinstance(node, AssignmentNode) else node, problems
        )
    return problems


def has_scalar_elements(node) -> bool:
    """Whether ``node`` was declared as a structured buffer with ``ScalarDataLayout``."""
    return bool(getattr(node, _MARK, False))
