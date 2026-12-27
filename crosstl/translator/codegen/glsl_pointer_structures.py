"""Structures with pointer members in GLSL output.

GLSL has no pointers (GLSL 4.60 section 4.1). A Metal argument buffer is a structure of pointers and textures, and
GLSL output writes each member that an entry point reads as a buffer or a texture of its own
(:mod:`.resource_aggregates`). Nothing then uses the structure, whose declaration ``uint* indices;`` no GLSL compiler
accepts, and neither does anything when the entry point reads other parameters alone.
:func:`drop_pointer_structures` leaves such a declaration out, together with the structures that only hold one. A
structure with a pointer that the program still uses is refused.
"""

from __future__ import annotations

import re

__all__ = ["drop_pointer_structures"]

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_STRUCTURE = re.compile(r"^struct (\w+) \{\n((?:[^{}])*)^\};\n\n?", re.M)
_POINTER_MEMBER = re.compile(r"^\s*\w+(?:\s*\*)+\s*(\w+)", re.M)
_WORD = re.compile(r"[A-Za-z_]\w*")


def drop_pointer_structures(code, refusal_type):
    """``code`` without the unused structures that hold a pointer, directly or in a member.

    ``refusal_type`` is the generator's lowering refusal.
    """
    if not isinstance(code, str):
        return code
    structures = {match.group(1): match for match in _STRUCTURE.finditer(code)}
    members = {
        name: _COMMENT.sub(" ", match.group(2)) for name, match in structures.items()
    }
    pointers = {name for name, text in members.items() if _POINTER_MEMBER.search(text)}
    if not pointers:
        return code
    words = {name: set(_WORD.findall(text)) for name, text in members.items()}
    holders = set(pointers)
    while True:
        more = {name for name in words if name not in holders and words[name] & holders}
        if not more:
            break
        holders |= more
    rest = _STRUCTURE.sub(
        lambda match: "" if match.group(1) in holders else match.group(0), code
    )
    pending = holders & set(_WORD.findall(_COMMENT.sub(" ", rest)))
    used = set()
    while pending:
        name = pending.pop()
        used.add(name)
        pending |= (words[name] & holders) - used
    refused = sorted(used & pointers)
    if refused:
        name = refused[0]
        member = _POINTER_MEMBER.search(members[name]).group(1)
        raise refusal_type(
            [
                f"member '{member}' of structure '{name}': GLSL has no pointers (GLSL 4.60 section 4.1), and the "
                "program uses the structure as a value"
            ]
        )
    return _STRUCTURE.sub(
        lambda match: match.group(0) if match.group(1) not in holders - used else "",
        code,
    )
