"""GNU statement expressions, ``({ int a = x; a > 3 ? a : 3; })``, in CUDA, HIP and OpenCL C sources.

Clang and GCC give one the value of its last statement (GCC manual, "Statements and Declarations in Expressions"), and
macros use it to evaluate each argument once. A lambda expression that is called where it stands does the same, and the
importers make a function of it: :func:`call_statement_expressions` runs before parsing and writes
``[&]() { int a = x; return a > 3 ? a : 3; }()``.

One that is a statement of its own keeps its form, and so does one that leaves the enclosing function or loop, which a
lambda cannot do; the parsers read the first and refuse the second.
"""

from __future__ import annotations

from .member_definitions import Tokens

__all__ = ["call_statement_expressions"]

_LEAVES = frozenset({"return", "break", "continue", "goto", "case", "default"})
_NOT_VALUES = frozenset(
    {"if", "for", "while", "do", "switch", "struct", "union", "enum", "typedef", "{"}
)


def _last_statement(source, opened, closed):
    """The index where the statement that ends the block from ``opened`` to ``closed`` starts, or ``None``."""
    text = source.text
    start = index = opened + 1
    while index < closed:
        if text[index] in ("(", "[", "{"):
            after = source.closing(index)
            if after is None:
                return None
            if text[index] == "{" and text[after] != ";":
                start = after
            index = after
            continue
        index += 1
        if text[index - 1] == ";" and index < closed:
            start = index
    return start if start < closed and text[closed - 1] == ";" else None


def call_statement_expressions(tokens, value, lexed):
    """``tokens`` with each statement expression whose value is used as a lambda expression that is called.

    ``value(token)`` is the text of a token and ``lexed(text)`` gives the tokens of a text.
    """
    source = Tokens(tokens, value)
    text, dropped, inserted = source.text, set(), {}
    for index in range(1, len(text) - 1):
        if text[index] != "(" or text[index + 1] != "{":
            continue
        end, closed = source.closing(index), source.closing(index + 1)
        if (
            end is None
            or closed != end - 1
            or text[index - 1] in (";", "{", "}")
            or not _LEAVES.isdisjoint(text[index:end])
        ):
            continue
        last = _last_statement(source, index + 1, closed - 1)
        if last is None or text[last] in _NOT_VALUES:
            continue
        dropped.add(source.at[index])
        dropped.add(source.at[end - 1])
        inserted[source.at[index]] = lexed("[&]()")
        inserted.setdefault(source.at[last], []).extend(lexed("return "))
        inserted[source.at[end - 1]] = lexed("()")
    if not dropped:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (*inserted.get(index, ()), *(() if index in dropped else (token,)))
    ]
