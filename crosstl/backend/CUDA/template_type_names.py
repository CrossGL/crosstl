"""Where the names of a template's type parameters are types.

``(T)-1`` and ``(T)*p`` convert when ``T`` is a type parameter of the template around them, and compute with a variable
``T`` anywhere else ([expr.cast]). A parser asks :class:`TemplateTypeNames` with the position of the name's token.
"""

from __future__ import annotations

__all__ = ["TemplateTypeNames"]

_OPENING, _CLOSING = frozenset("([{"), frozenset(")]}")


class TemplateTypeNames:
    """The type parameters in ``words``, the texts of a file's tokens, each with the tokens it is visible in."""

    def __init__(self, words):
        self._visible = {}
        for start, word in enumerate(words):
            if word == "template" and _following(words, start)[:1] == ["<"]:
                names, end = _header(words, words.index("<", start) + 1)
                last = _declaration_end(words, end) if names else end
                for name in names:
                    self._visible.setdefault(name, []).append((start, last))

    def names_type(self, name, position) -> bool:
        return any(start < position < end for start, end in self._visible.get(name, ()))


def _following(words, position):
    """The words behind ``position``, without line breaks and the dots of a parameter pack."""
    following = words[position + 1 : position + 6]
    return [word for word in following if word != "..." and not word.isspace()]


def _header(words, position):
    """The type parameters of the list that starts at ``position``, and the position behind its ``>``."""
    names, angles, brackets = [], 1, 0
    while position < len(words) and angles > 0:
        word = words[position]
        if word in _OPENING:
            brackets += 1
        elif word in _CLOSING:
            brackets -= 1
        elif brackets == 0 and word == "<":
            angles += 1
        elif brackets == 0 and word in (">", ">>"):
            angles -= len(word)
        elif angles == 1 and word in ("typename", "class"):
            names.extend(filter(str.isidentifier, _following(words, position)[:1]))
        position += 1
    return names, position


def _declaration_end(words, position):
    """The position behind the declaration that starts at ``position``: its ``;`` or the brace that closes it."""
    depth = 0
    for index in range(position, len(words)):
        word = words[index]
        if word in _OPENING:
            depth += 1
        elif word in _CLOSING:
            depth -= 1
            if depth == 0 and word == "}":
                return index + 1
        elif word == ";" and depth == 0:
            return index + 1
    return len(words)
