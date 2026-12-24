"""Names of an HLSL program that a cast may name.

``(a) + b`` is a sum when ``a`` is a variable and the cast of ``+b`` when ``a`` is a type. The tokens before the
operator do not tell which, so the parser asks what the program declares ``a`` as.
"""

from __future__ import annotations

__all__ = ["value_names"]

_TYPE_WORDS = frozenset({"struct", "class", "enum", "interface", "typename"})
# What stands before a declared name, besides a type, and what stands after it.
_BEFORE = frozenset({"IDENTIFIER", "COMMA", "GREATER_THAN", "RBRACKET", "LBRACE"})
_AFTER = frozenset(
    {"EQUALS", "SEMICOLON", "COMMA", "RPAREN", "LBRACKET", "COLON", "LBRACE", "RBRACE"}
)
_CLOSING = {"LBRACE": 1, "LPAREN": 1, "RBRACE": -1, "RPAREN": -1}


def _type_names(tokens):
    """The names that ``tokens`` declare as types: structures, enumerations, aliases and template parameters."""
    names = set()
    for index, (_kind, text) in enumerate(tokens):
        following = tokens[index + 1 : index + 3]
        if text in _TYPE_WORDS and following:
            # ``enum class Name``
            if following[0][1] in _TYPE_WORDS and len(following) > 1:
                following = following[1:]
            names.add(following[0][1])
        elif text == "using" and len(following) > 1 and following[1][0] == "EQUALS":
            names.add(following[0][1])
        elif text == "typedef":
            depth = 0
            for position in range(index + 1, len(tokens)):
                kind = tokens[position][0]
                if kind == "SEMICOLON" and depth == 0:
                    break
                depth += _CLOSING.get(kind, 0)
                after = tokens[position + 1][0] if position + 1 < len(tokens) else ""
                if depth == 0 and after in ("SEMICOLON", "COMMA", "LBRACKET"):
                    names.add(tokens[position][1])
    return names


def value_names(tokens, type_tokens):
    """The identifiers that ``tokens`` declare as variables or parameters and never as types.

    ``type_tokens`` are the kinds of the tokens that spell a type.
    """
    names = set()
    before = _BEFORE | type_tokens
    for index in range(1, len(tokens) - 1):
        kind, text = tokens[index]
        if (
            kind == "IDENTIFIER"
            and tokens[index + 1][0] in _AFTER
            and tokens[index - 1][0] in before
        ):
            names.add(text)
    return frozenset(names - _type_names(tokens))
