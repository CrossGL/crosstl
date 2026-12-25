"""Local references to an object or one of its members, such as ``constant auto& strides = params.strides;``.

The reference names the object itself ([dcl.init.ref]/5) for its whole life, so every use can name that object
instead. That gives ``strides[i]`` the element type of ``params.strides`` before any template argument is deduced
from it, and leaves targets without local references nothing to express.

Only ``auto&`` and ``metal::array<T, N>&`` declarations bound to a path of names joined by ``.`` are replaced: a
pointer or an index in the initializer could change after the reference is bound. The elements a lane holds of a matrix,
``results[i * N + j].thread_elements()``, are replaced as well where nothing in the scope writes the index. A vector
swizzle is a value, not an object, and a name declared again inside the reference's scope would make the path mean
something else.
"""

from __future__ import annotations

import re
from typing import Any

from .identifier_scan import named_identifiers

__all__ = ["replace_reference_locals"]

_DECLARATION_RE = re.compile(
    r"(?<=[;{}])\s*(?P<declaration>(?:(?:const|constant|device|thread|threadgroup)\s+)*"
    r"(?:auto\s*&|(?:::\s*)?(?:metal\s*::\s*)?array\s*<[^;{}()&=]*>\s*&)"
    r"\s*(?P<name>[A-Za-z_]\w*)\s*=\s*(?:(?P<path>[A-Za-z_]\w*(?:\s*\.\s*[A-Za-z_]\w*)*)"
    r"|(?P<lane>[A-Za-z_]\w*(?:\s*\[[\w\s+*-]*\])?(?:\s*\.\s*[A-Za-z_]\w*)*\s*\.\s*thread_elements\s*\(\s*\)))\s*;)"
)
_WRITTEN_AFTER_RE = re.compile(r"\s*(?:\+\+|--|(?:[-+*/%&|^]|<<|>>)?=(?!=))")
_WRITTEN_BEFORE_RE = re.compile(r"(?:\+\+|--|(?<!&)&)\s*\Z")
_SWIZZLE_RE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}")
_MEMBER_ACCESS_RE = re.compile(r"(?:\.|->|::)\s*\Z")
# What precedes a declared name: a statement or `for` header that begins with a type, or an earlier declarator.
_DECLARED_RE = re.compile(
    r"(?:[;{}]|\bfor\s*\()\s*(?!return\b|else\b|case\b|delete\b)"
    r"[A-Za-z_][\w:]*(?:\s+[A-Za-z_][\w:]*)*(?:\s*<[^;{}()]*>)?(?:\s*[*&]\s*|\s+|(?<=>)\s*)\Z"
)
_LATER_DECLARATOR_RE = re.compile(r",\s*[*&]?\s*\Z")


def _declares(masked: str, start: int, end: int) -> bool:
    """Whether the name at ``start`` may be declared there."""
    before = masked[max(0, start - 300) : start]
    if _DECLARED_RE.search(before):
        return True
    return _LATER_DECLARATOR_RE.search(before) is not None and bool(
        re.match(r"\s*(?:=(?!=)|;|\[[^\]]*\]\s*(?:=(?!=)|;))", masked[end:])
    )


def replace_reference_locals(preprocessor: Any, code: str) -> str:
    """``code`` with the uses of its local references written as the object they are bound to."""
    if "&" not in code:
        return code
    position = 0
    while True:
        masked = preprocessor._mask_comments_and_literals(code)
        match = _DECLARATION_RE.search(masked, position)
        if match is None:
            return code
        position = match.end() - 1
        replacements = _uses(preprocessor, code, masked, match)
        if replacements is None:
            continue
        start, end = match.span("declaration")
        blank = "".join("\n" if char == "\n" else " " for char in code[start:end])
        code = preprocessor._apply_text_replacements(
            code, [(start, end, blank), *replacements]
        )
        position = match.start()


def _uses(preprocessor: Any, code: str, masked: str, match: re.Match):
    """The replacements of the reference's uses, or ``None`` when the declaration has to stay."""
    lane = match.group("lane")
    names = [part.strip() for part in (match.group("path") or lane).split(".")]
    name, root = match.group("name"), names[0]
    parts = {root}
    if lane:
        parts = set(re.findall(r"[A-Za-z_]\w*", names[0]))
        root = re.match(r"\w+", names[0]).group()
    if name in parts or any(_SWIZZLE_RE.fullmatch(member) for member in names[1:]):
        return None
    scopes = preprocessor._find_lexical_brace_scopes(code)
    declared_at = match.start("name")
    _start, scope_end = preprocessor._innermost_lexical_scope(
        scopes, declared_at, len(code)
    )
    if scope_end >= len(code):
        return None
    path = ".".join(names)
    indices = parts - {root}
    replacements = []
    for use in named_identifiers(masked[:scope_end], {name, *parts}, match.end()):
        if _MEMBER_ACCESS_RE.search(masked, max(0, use.start() - 40), use.start()):
            continue
        if _declares(masked, *use.span()):
            return None
        if use.group() in indices and (
            _WRITTEN_AFTER_RE.match(masked, use.end())
            or _WRITTEN_BEFORE_RE.search(masked, 0, use.start())
        ):
            return None
        if use.group() == name:
            replacements.append((*use.span(), path))
    return replacements
