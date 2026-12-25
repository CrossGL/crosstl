"""Slang string literals as one form, and the strings ``printf`` prints.

Raw literals, adjacent literals and hexadecimal escapes become one ordinary literal. No shader language passes a string
as a value, so a literal printed with ``%s`` becomes a part of the format::

    printf("%s: %d\\n", "count" "er", n);        printf("counter: %d\\n", n);
"""

from __future__ import annotations

import re

__all__ = ["print_arguments", "string_literal", "without_raw_strings"]

_RAW = re.compile(r'(?<![\w"])R"([^()\\\s]{0,16})\(([\s\S]*?)\)\1"')
_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{1,2})|\r?\n|[\s\S])")
_CONVERSION = re.compile(r"%(?:%|[-+ #0]*[\d.]*(?:v\d)?(?:hh|h|ll|l|z|t|j)?([a-zA-Z]))")
_SPECIAL = str.maketrans(
    {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}
)


def _written(text):
    return text.translate(_SPECIAL)


def without_raw_strings(code):
    """``code`` with ``R"x(text)x"`` written as an ordinary literal."""
    return _RAW.sub(lambda match: f'"{_written(match[2])}"', code)


def _plain(match):
    """An escape sequence without line continuations and hexadecimal digits."""
    if match[1]:
        return _written(chr(int(match[1], 16)))
    return "" if match[0].endswith("\n") else match[0]


def string_literal(texts):
    """One literal with the text of the adjacent literals ``texts``."""
    made = "".join(_ESCAPE.sub(_plain, text[1:-1]) for text in texts)
    return f'"{made}"'


def _is_literal(node):
    return isinstance(node, str) and node.startswith('"')


def print_arguments(arguments):
    """The arguments of ``printf`` with its printed string literals moved into the format."""
    if not arguments or not _is_literal(arguments[0]):
        return arguments
    if not any(_is_literal(item) for item in arguments[1:]):
        return arguments
    rest, kept = list(arguments[1:]), []

    def filled(match):
        if match[1] is None or not rest:
            return match[0]
        value = rest.pop(0)
        if match[0] == "%s" and _is_literal(value):
            return value[1:-1].replace("%", "%%")
        kept.append(value)
        return match[0]

    text = _CONVERSION.sub(filled, arguments[0])
    return [text, *kept, *rest]
