"""Types named with their keyword, as C headers write them: ``struct Ray r;``, ``const device struct Ray* rays``.

C++ calls this an elaborated type specifier ([dcl.type.elab]) and gives it the meaning of the bare name.
:func:`name_elaborated_types` leaves the keyword out, for the names that the source declares. Definitions, forward
declarations and template parameters (``template <class T>``) keep it.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["name_elaborated_types"]

_NAMED = re.compile(
    r"\b(?P<keyword>struct|class|union|enum)(?P<space>\s+)(?!class\b|struct\b)(?P<name>[A-Za-z_]\w*)\b"
    r"(?!\s*(?:\{|final\b))"
)
_DECLARED = re.compile(
    r"\b(?:struct|class|union|enum(?:\s+(?:class|struct))?)\b(?:\s*\[\[[^\]]*\]\])*\s*(?:alignas\s*\([^()]*\)\s*)?"
    r"(?P<name>[A-Za-z_]\w*)\s*(?:final\s*)?(?::(?!:)[^{};()]*)?\{"
)
_ARGUMENTS = re.compile(r"\s*<")
_DECLARES = re.compile(r"\s*(?:\{|;|:(?!:)|final\b)")


def name_elaborated_types(code: str) -> str:
    """Return ``code`` with types of its own named without ``struct``, ``class``, ``union`` or ``enum``."""
    if _NAMED.search(code) is None:
        return code
    masked = mask_comments_and_literals(code)
    declared = {match["name"] for match in _DECLARED.finditer(masked)}
    pieces: list[str] = []
    cursor = 0
    for match in _NAMED.finditer(masked):
        if match["name"] not in declared or _declares(masked, match):
            continue
        pieces += [code[cursor : match.start()], "\n" * match["space"].count("\n")]
        cursor = match.start("name")
    return "".join([*pieces, code[cursor:]])


def _declares(masked: str, match) -> bool:
    """Whether ``match`` begins a definition, a specialization or a declaration of the type itself."""
    end = match.end()
    if _ARGUMENTS.match(masked, end):
        end = _arguments_end(masked, masked.index("<", end))
    following = _DECLARES.match(masked, end)
    if following is None:
        return False
    # The end of `using Own = struct Ray;` declares another name.
    return not (
        following.group().endswith(";")
        and masked[max(match.start() - 200, 0) : match.start()].rstrip().endswith("=")
    )


def _arguments_end(masked: str, opening: int) -> int:
    depth = 0
    for position in range(opening, len(masked)):
        character = masked[position]
        if character in "<>":
            depth += 1 if character == "<" else -1
            if not depth:
                return position + 1
        elif character in ";{}":
            break
    return opening
