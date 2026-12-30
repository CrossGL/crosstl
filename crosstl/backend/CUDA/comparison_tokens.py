"""``a < b && c[a] > d`` in CUDA, HIP and OpenCL C sources: a comparison, not the type ``a<b && c[a]>``.

A ``<`` after a name opens template arguments only where the name is a template (C++17 [temp.names]p3). The parsers
decide from the tokens that follow, and those of ``tid < s && shr[tid] > shr[tid + s]`` may also be the declaration
of an array ``shr`` of a type ``tid<...>``. :func:`mark_comparisons` runs before parsing. After a name that the
program declares as a variable and never as a template, it gives the ``<`` the kind of ``<=``, which has the same
precedence and never opens template arguments. The text of the token stays ``<``. A ``<`` behind a parenthesis, a
subscript or a number compares as well: ``((v) < (lo)) ? (lo) : (((v) > (hi)) ? (hi) : (v))``, as macros write it.

The scan does not follow scopes. A name that is a variable in one place and a template in another keeps its ``<``.
"""

from __future__ import annotations

import re

from .hidden_names import NamespaceValue

__all__ = ["mark_comparisons"]

_WORD = re.compile(r"[A-Za-z_]\w*")
# Words that a declared variable does not follow directly.
_NOT_TYPES = frozenset(
    "case class co_return concept delete else enum goto namespace new operator return struct template throw "
    "typename union using".split()
)
_AFTER_TYPE = frozenset({"*", "&", "&&", ">", ">>"})
_AFTER_NAME = frozenset({",", ")", "=", ";", "[", ":", "{", ">"})
_AFTER_NEXT_NAME = frozenset({";", "=", "["})
_OPEN, _CLOSE = {"<": 1}, {">": 1, ">>": 2, ">>>": 3}
_TYPE_WORDS = frozenset(
    "const volatile typename void bool char short int long unsigned signed float double".split()
)
_VECTOR_MEMBERS = frozenset("xyzw")


def _follows_a_value(values, at):
    """Whether the ``<`` at ``at`` stands behind the end of an expression that names no template."""
    before = values[at - 1]
    if before == ")":
        # ``call.operator()<int>(a)`` calls a template.
        return values[max(at - 3, 0) : at] != ["operator", "(", ")"]
    if before != "]":
        return before[:1].isdigit()
    depth = 0
    for index in range(at - 1, 0, -1):
        depth += (values[index] == "]") - (values[index] == "[")
        if not depth:
            # ``[&]<typename T>(T a) { ... }`` is a lambda and not a subscript.
            named = _WORD.fullmatch(values[index - 1])
            return (named and named[0] != "return") or values[index - 1] in (")", "]")
    return False


def _template_names(values):
    """The names in the declarator of each template, up to its parameters or body."""
    names = set()
    for start, value in enumerate(values):
        if value != "template" or values[start + 1 : start + 2] != ["<"]:
            continue
        index, depth = start + 1, 0
        while index < len(values):
            depth += _OPEN.get(values[index], 0) - _CLOSE.get(values[index], 0)
            index += 1
            if depth <= 0:
                break
        while index < len(values) and values[index] not in "(){};=":
            names.add(values[index])
            index += 1
    return names


def _variable_names(values):
    names = set()
    for previous, value, following in zip(values, values[1:], values[2:]):
        if not _WORD.fullmatch(value):
            continue
        typed = previous in _AFTER_TYPE or (
            _WORD.fullmatch(previous) and previous not in _NOT_TYPES
        )
        if (typed and following in _AFTER_NAME) or (
            previous == "," and following in _AFTER_NEXT_NAME
        ):
            names.add(value)
    return names


def mark_comparisons(tokens, value, compared):
    """``tokens`` with ``compared(token)`` in place of each ``<`` that compares a variable.

    ``value(token)`` is the text of a token.
    """
    significant = [index for index, token in enumerate(tokens) if value(token).strip()]
    values = [value(tokens[index]) for index in significant]
    if "<" not in values:
        return tokens
    variables = _variable_names(values) - _template_names(values)
    marked = list(tokens)
    for at, text in enumerate(values):
        if text != "<" or at == 0:
            continue
        if _follows_a_value(values, at) or isinstance(values[at - 1], NamespaceValue):
            marked[significant[at]] = compared(tokens[significant[at]])
            continue
        if values[at - 1] not in variables and not (
            # The members of the built-in vectors: ``v.x < w.y ? a : b > (c)``.
            values[at - 1] in _VECTOR_MEMBERS and values[max(at - 2, 0)] == "."
        ):
            continue
        if at > 1 and values[at - 2] == "::":
            # ``S::f<int>(x)`` calls a template of ``S``, and ``::M < x`` compares the variable of the program.
            before = values[at - 3] if at > 2 else ""
            if before == ">" or (_WORD.fullmatch(before) and before not in _NOT_TYPES):
                continue
        # ``max<int>(a, b)`` calls the template although ``max`` is also a variable; ``i < int(x)`` compares.
        after = values[at + 1 : at + 3]
        if after and after[0] in _TYPE_WORDS and after[1:] != ["("]:
            continue
        marked[significant[at]] = compared(tokens[significant[at]])
    return marked
