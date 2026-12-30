"""Recursive functions of a Metal source that nothing it exports calls.

A header may define functions in terms of each other::

    float log_gamma(float x);
    float gamma(float x) { return x < 12.0f ? series(x) : exp(log_gamma(x)); }
    float log_gamma(float x) { return x < 12.0f ? log(gamma(x)) : asymptotic(x); }

Metal compiles them, and a kernel that calls neither runs. Most targets reject the definitions themselves, and none can
carry the call depth a reached recursion needs, so CrossGL refuses the cycle. A function that is not used needs no
definition ([basic.def.odr]), so such a cycle and the unused functions that call it are left out instead.

A ``[[visible]]`` function is used too, since the host can put it into a table that a kernel calls.

Calls are matched by name, which can only make more functions count as used. A source without an entry point is a
library whose functions its includers call, so it is kept whole.
"""

from __future__ import annotations

import re
from typing import Any, Iterator

from .external_functions import iterate_nodes
from .free_operator_names import OPERATOR_HELPER_PREFIX

__all__ = ["drop_unused_recursive_functions"]

_NAME_RE = re.compile(r"[A-Za-z_]\w*")


def _short(name: Any) -> str:
    return str(name).split("<", 1)[0].rsplit("::", 1)[-1]


def _named(root: Any, names: set[str]) -> set[str]:
    """The function ``names`` that occur anywhere under ``root``."""

    found: set[str] = set()
    for node in iterate_nodes(root):
        for value in vars(node).values():
            if isinstance(value, str) and not names.isdisjoint(
                words := _NAME_RE.findall(value)
            ):
                found.update(names.intersection(words))
    return found


def _is_exported(function: Any) -> bool:
    """Whether the host can run ``function``: an entry point, or a ``[[visible]]`` one that it puts into a table."""

    return bool(getattr(function, "qualifier", None)) or any(
        getattr(attribute, "name", None) == "visible"
        for attribute in getattr(function, "attributes", None) or []
    )


def _reached(starts: set[str], calls: dict[str, set[str]]) -> set[str]:
    reached = set()
    pending = list(starts)
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(calls.get(name, ()))
    return reached


def _other_content(ast: Any) -> Iterator[Any]:
    for field, value in vars(ast).items():
        if field not in {"functions", "function_prototypes", "function_declarations"}:
            yield value


def drop_unused_recursive_functions(ast: Any) -> None:
    """Remove from ``ast`` the unused functions that are recursive or call a recursive one."""

    functions = [
        function
        for function in getattr(ast, "functions", None) or []
        if getattr(function, "name", None)
    ]
    if not any(getattr(function, "qualifier", None) for function in functions):
        return
    defined: dict[str, list[Any]] = {}
    for function in functions:
        defined.setdefault(_short(function.name), []).append(function)
    names = set(defined)
    calls: dict[str, set[str]] = {}
    for name, overloads in defined.items():
        calls[name] = set().union(
            *(_named(getattr(function, "body", None), names) for function in overloads)
        )
        if len(overloads) > 1:
            # One overload calling another is no recursion.
            calls[name].discard(name)
    recursive = {name for name in names if name in _reached(calls[name], calls)}
    if not recursive:
        return
    roots = {
        name
        for name, overloads in defined.items()
        if any(_is_exported(function) for function in overloads)
        # ``a + b`` calls an operator helper that it does not name.
        or name.startswith(OPERATOR_HELPER_PREFIX)
    }
    for content in _other_content(ast):
        roots |= _named(content, names)
    used = _reached(roots, calls)
    unused = {
        name
        for name in names - used
        if not recursive.isdisjoint(_reached({name}, calls))
    }
    if unused:
        ast.functions = [
            function
            for function in ast.functions
            if _short(getattr(function, "name", "")) not in unused
        ]
