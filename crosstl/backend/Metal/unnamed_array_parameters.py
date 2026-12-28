"""Names for the function parameters that refer to an array without one.

``template <typename T, int N> constexpr int count(const constant T (&)[N])`` only takes the length of its argument, so
it does not name the parameter ([dcl.name]). Every pass that deduces the length, and the parser, reads the declarator
of a named parameter, ``const constant T (&unnamed_array)[N]``, which declares the same function.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["name_array_parameters"]

_UNNAMED = re.compile(r"\(\s*(?:&&?|\*)\s*(?P<name>)\)(?=\s*\[)")
_FUNCTION_NAME = re.compile(r"\b(?P<name>[A-Za-z_]\w*)\s*$")
_NOT_FUNCTIONS = frozenset(
    {"alignof", "decltype", "for", "if", "noexcept", "return", "sizeof", "switch"}
    | {"typeof", "while"}
)
_AFTER_PARAMETERS = re.compile(
    r"\s*(?:\{|;|->|\[\[|(?:const|thread|device|constant)\b)"
)


def _parameter_list(masked, position):
    """The parenthesis that opens the parameter list which holds the parameter at ``position``, or ``None``."""
    depth = angles = 0
    for index in range(position - 1, -1, -1):
        character = masked[index]
        if character in ")]}":
            depth += 1
        elif character == "(" and depth == 0:
            return index if angles == 0 else None
        elif character in "([{":
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and character == ";":
            return None
        elif depth == 0 and character == ">" and masked[index - 1] != "-":
            angles += 1
        elif depth == 0 and character == "<":
            angles -= 1
            if angles < 0:
                return None
    return None


def _list_end(masked, opened):
    depth = 0
    for match in re.finditer(r"[()]", masked[opened:]):
        depth += 1 if match.group() == "(" else -1
        if depth == 0:
            return opened + match.end()
    return None


def _is_parameter(masked, position):
    opened = _parameter_list(masked, position)
    if opened is None:
        return False
    function = _FUNCTION_NAME.search(masked, max(0, opened - 200), opened)
    if function is None or function["name"] in _NOT_FUNCTIONS:
        return False
    end = _list_end(masked, opened)
    return end is not None and _AFTER_PARAMETERS.match(masked, end) is not None


def name_array_parameters(code: str) -> str:
    """``code`` with a name for each unnamed reference or pointer to an array among its functions' parameters."""
    if _UNNAMED.search(code) is None:
        return code
    masked = mask_comments_and_literals(code)
    pieces, done, count = [], 0, 0
    for match in _UNNAMED.finditer(masked):
        if not _is_parameter(masked, match.start()):
            continue
        name = f"unnamed_array_{count}"
        while re.search(rf"\b{name}\b", masked):
            count += 1
            name = f"unnamed_array_{count}"
        count += 1
        pieces += [code[done : match.start("name")], name]
        done = match.start("name")
    return "".join(pieces) + code[done:]
