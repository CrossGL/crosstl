"""Token-level rules of HLSL 2021 template syntax: where an argument list ends, and the keywords that only parse.

``g<(5 > 3)>()`` compares inside parentheses, so its first ``>`` does not close the list (C++17 17.2). Outside the
name of a declared template, ``x < (y) && z > (w)`` stays two comparisons, so only a declared template's name may be
followed by an argument list that holds parentheses. ``typename`` before a dependent type and ``template`` before a
dependent member name tell a C++ parser what the name is; they change nothing here and are dropped.
"""

from __future__ import annotations

from ...translator.declared_values import names_a_value

__all__ = [
    "declared_template_names",
    "template_argument_list_end",
    "without_disambiguators",
]

_ENDS_EXPRESSION = frozenset({"SEMICOLON", "RPAREN", "RBRACE"})
# Operators that stand between comparisons, as in ``a < b && c > (d)``, and in the arguments of a declared template only.
_JOINS_COMPARISONS = frozenset(
    """LOGICAL_AND LOGICAL_OR QUESTION EQUAL NOT_EQUAL LESS_EQUAL GREATER_EQUAL BITWISE_AND BITWISE_OR BITWISE_XOR
    EQUALS""".split()
)


def _is_word(token, word):
    return token[0] == "IDENTIFIER" and token[1] == word


def _parameter_list_end(tokens, start):
    """The index after the ``>`` that closes the ``template <`` list whose ``<`` is at ``start``."""
    depth = 0
    for index in range(start, len(tokens)):
        kind = tokens[index][0]
        if kind == "LESS_THAN":
            depth += 1
        elif kind == "GREATER_THAN":
            depth -= 1
        elif kind == "SHIFT_RIGHT":
            depth -= 2
        if depth <= 0:
            return index + 1
    return len(tokens)


def _template_lists(tokens):
    """The ``(start, end)`` of each ``template <...>`` parameter list."""
    for index, token in enumerate(tokens[:-1]):
        if _is_word(token, "template") and tokens[index + 1][0] == "LESS_THAN":
            yield index + 1, _parameter_list_end(tokens, index + 1)


def declared_template_names(tokens):
    """The names that the program's ``template <...>`` declarations declare."""
    names = set()
    for _, end in _template_lists(tokens):
        previous = None
        for token in tokens[end:]:
            kind, value = token[0], token[1]
            if kind in {
                "LPAREN",
                "LBRACE",
                "SEMICOLON",
                "EQUALS",
                "COLON",
                "LESS_THAN",
            }:
                # ``vector<T, N> f(`` names its return type's template first.
                if previous is not None:
                    names.add(previous)
                if kind in {"LPAREN", "LBRACE", "SEMICOLON", "EQUALS"}:
                    break
            previous = value if isinstance(value, str) else None
    return frozenset(names)


def without_disambiguators(tokens):
    """``tokens`` without the ``typename`` and ``template`` keywords that only guide a C++ parser."""
    tokens = list(tokens)
    if not any(
        _is_word(token, "typename") or _is_word(token, "template") for token in tokens
    ):
        return tokens
    introduces = set()
    for start, end in _template_lists(tokens):
        depth = 0
        for index in range(start, end):
            kind = tokens[index][0]
            if kind == "LESS_THAN":
                depth += 1
            elif kind == "GREATER_THAN":
                depth -= 1
            # ``typename T`` introduces a parameter; after ``=`` it precedes a dependent type.
            if depth == 1 and kind in {"LESS_THAN", "COMMA"}:
                introduces.add(index + 1)
    kept = []
    for index, token in enumerate(tokens):
        if _is_word(token, "typename") and index not in introduces:
            continue
        if (
            _is_word(token, "template")
            and index
            and tokens[index - 1][0]
            in {
                "DOT",
                "COLON",
            }
        ):
            continue
        kept.append(token)
    return kept


def template_argument_list_end(parser):
    """``(index after the closing ">", whether it has several arguments)`` of the list at the current token.

    ``(None, False)`` when the tokens are not an argument list.
    """
    tokens, start = parser.tokens, parser.current_index
    if tokens[start][0] != "LESS_THAN":
        return None, False
    named = start > 0 and tokens[start - 1][1] in parser.template_names
    depth = parentheses = 0
    has_comma = False
    for index in range(start, len(tokens)):
        kind = tokens[index][0]
        if kind == "LPAREN" and named:
            parentheses += 1
        elif parentheses:
            if kind in {"SEMICOLON", "RBRACE", "EOF"}:
                break
            parentheses -= kind == "RPAREN"
        elif kind == "LESS_THAN":
            depth += 1
        elif kind == "GREATER_THAN":
            depth -= 1
        elif kind == "SHIFT_RIGHT" and depth > 1:
            depth -= 2
        elif kind == "COMMA" and depth == 1:
            has_comma = True
        elif kind == "EOF" or (depth == 1 and kind in _ENDS_EXPRESSION):
            break
        elif kind in _JOINS_COMPARISONS and not named:
            break
        if depth == 0:
            if has_comma and not named and names_a_value(tokens, start - 1):
                break  # ``f(a < b, c > (d))``
            return index + 1, has_comma
    return None, False
