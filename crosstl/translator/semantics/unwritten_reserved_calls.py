"""Calls to names reserved to the implementation that a generator copied into its output.

:mod:`.declared_functions` lets a call to an undeclared ``__name`` pass, because an importer keeps the intrinsics of
its language that way (CUDA's ``__umulhi``) and a generator may express them. A generator that has no lowering for
one wrote the call unchanged, which the target's compiler rejects as an undeclared identifier.
:func:`refuse_copied_reserved_calls` reads the generated program for each such call of the source and raises
:class:`.declared_functions.UndeclaredFunctionError` when the program calls the name without declaring it.
"""

from __future__ import annotations

import re

from .declared_functions import UndeclaredFunctionError, reserved_function_calls

__all__ = ["refuse_copied_reserved_calls", "reserved_calls"]

# Names a target's own compiler or library defines. CUDA, HIP and OpenCL C define many and are not checked.
_TARGET_PREFIXES = {
    "metal": ("__metal_", "__builtin_"),
    "directx": (),
    "slang": (),
    "wgsl": (),
    "mojo": (),
}
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# What may stand before a call at the start of a statement without declaring the name it calls.
_STATEMENT_WORDS = frozenset({"return", "else", "do", "case", "default", "discard"})
_DECLARATION = r"(?m)^[ \t]*(?P<words>(?:(?:#define|[A-Za-z_][\w:<>,]*(?:\[\w*\])*)[ \t]+[*&]?)+)%s[ \t]*[(<\[]"


def reserved_calls(program, target):
    """``{name: call}`` for the undeclared reserved names ``program`` calls, for a target that is checked."""
    if target not in _TARGET_PREFIXES:
        return {}
    known = _TARGET_PREFIXES[target]
    return {
        name: node
        for name, node in reserved_function_calls(program).items()
        if not (known and name.startswith(known))
    }


def refuse_copied_reserved_calls(calls, code, target):
    """Raise for the first of ``calls`` (:func:`reserved_calls`) that ``code`` still makes and does not declare."""
    if not calls or not isinstance(code, str):
        return
    text = _COMMENT.sub(" ", code)
    for name, node in calls.items():
        # A WGSL name cannot start with two underscores, so its generator writes ``name_``.
        written = f"{name.lstrip('_')}_" if target == "wgsl" else name
        if re.search(rf"\b{re.escape(written)}[ \t]*\(", text) and not _declares(
            text, written
        ):
            raise UndeclaredFunctionError(
                target, name, source_location=getattr(node, "source_location", None)
            )


def _declares(text, name):
    return any(
        match["words"].split()[-1] not in _STATEMENT_WORDS
        for match in re.finditer(_DECLARATION % re.escape(name), text)
    )
