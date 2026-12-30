"""Names that ``using`` and ``typedef`` give to ``metal::array`` types, replaced by the types.

``using Key = array<uint, 4>;`` (MSL 4, section 2.12, and [dcl.typedef]) names an array, and CrossGL's aliases name
types without extents. The type itself can stand everywhere the name can: ``thread Key& k`` is
``thread array<uint, 4>& k`` and ``Table<Key>`` is ``Table<array<uint, 4>>``. :mod:`.typedef_declarators` does the same
for ``typedef uint Key[4]``, whose extents belong to a declarator.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["expand_standard_array_names"]

_ARRAY = r"(?:const\s+)?(?:(?:::\s*)?metal\s*::\s*)?array\s*<[^;{}=]*>"
_ALIAS = re.compile(
    rf"(?<![\w.])(?:using\s+(?P<used>[A-Za-z_]\w*)\s*=\s*(?P<used_type>{_ARRAY})"
    rf"|typedef\s+(?P<type>{_ARRAY})\s+(?P<name>[A-Za-z_]\w*))\s*;"
)
_BRACE = re.compile(r"[{}]")


def _scope_end(masked, start):
    depth = 0
    for brace in _BRACE.finditer(masked, start):
        depth += 1 if brace.group() == "{" else -1
        if depth < 0:
            return brace.start()
    return len(masked)


def expand_standard_array_names(code: str) -> str:
    """Write the array type for each name of one in ``code``; the declarations of the names stay."""
    if _ALIAS.search(code) is None:
        return code
    position = 0
    while True:
        masked = mask_comments_and_literals(code)
        alias = _ALIAS.search(masked, position)
        if alias is None:
            return code
        position = alias.end()
        if masked[: alias.start()].rstrip().endswith(">"):
            continue  # An alias template takes arguments.
        name = alias["used"] or alias["name"]
        group = "used_type" if alias["used"] else "type"
        spelled = code[alias.start(group) : alias.end(group)]
        pieces, cursor = [code[:position]], position
        for use in re.finditer(
            rf"(?<![\w.])(?<!->)(?<!::)\b{name}\b",
            masked[: _scope_end(masked, position)],
        ):
            if use.start() >= position:
                pieces += [code[cursor : use.start()], spelled]
                cursor = use.end()
        code = "".join([*pieces, code[cursor:]])
