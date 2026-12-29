"""Structures that only wrap an array, which SPIRV-Cross declares for every array it passes or returns by value.

::

    template <typename T, size_t Num>
    struct spvUnsafeArray {
        T elements[Num ? Num : 1];
        thread T& operator [] (size_t pos) thread { return elements[pos]; }
        constexpr const device T& operator [] (size_t pos) const device { return elements[pos]; }
        ...
    };

Such a structure has the layout, the elements and the copies of ``array<T, Num>`` (MSL 4, section 2.12), which every
later pass knows. :func:`unwrap_array_structures` writes the library's type for it, ``x`` for ``x.elements``, and
``array<float, 2>{a, b}`` for ``array<float, 2>({a, b})``, which copies an array made of the list.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["unwrap_array_structures"]

_WRAPPER = re.compile(
    r"\btemplate\s*<\s*(?:typename|class)\s+(?P<type>\w+)\s*,\s*(?:const\s+)?"
    r"(?:(?:metal::)?(?:size_t|uint|int|ushort|uint32_t)|unsigned(?:\s+int)?)\s+(?P<size>\w+)\s*>\s*"
    r"struct\s+(?P<name>\w+)\s*\{"
)
_ARRAY_TYPE = re.compile(r"(?<![\w:.])(?:metal\s*::\s*)?array\s*<")
_PAIRS = {"(": ")", "{": "}", "<": ">", "[": "]"}


def unwrap_array_structures(code: str) -> str:
    """``code`` with the library's ``array`` for each structure template that only wraps an array."""
    if "operator" in code and not re.search(r"\b(?:struct|class)\s+array\b", code):
        masked = mask_comments_and_literals(code)
        for match in reversed(list(_WRAPPER.finditer(masked))):
            member = _wrapped_member(masked, match)
            if member is not None:
                code = _unwrap(code, masked, match, member)
                masked = mask_comments_and_literals(code)
    if "array" in code and re.search(r">\s*\(\s*\{", code):
        code = _without_copied_lists(code)
    return code


def _closing(text, start):
    """The position of the delimiter that closes the one at ``start``, or -1."""
    opener, closer, depth = text[start], _PAIRS[text[start]], 0
    for index in range(start, len(text)):
        if text[index] == opener:
            depth += 1
        elif text[index] == closer:
            depth -= 1
            if not depth:
                return index
        elif opener == "<" and text[index] in ";{":
            return -1
    return -1


def _wrapped_member(masked, match):
    """The name of the array when the structure of ``match`` holds nothing else, and subscripts give its elements."""
    end = _closing(masked, match.end() - 1)
    if end < 0:
        return None
    kind, size = re.escape(match["type"]), re.escape(match["size"])
    body = masked[match.end() : end]
    member = re.search(
        rf"\b{kind}\s+(\w+)\s*\[\s*(?:{size}|\(?\s*{size}\s*\?\s*{size}\s*:\s*1\s*\)?)\s*\]\s*;",
        body,
    )
    if member is None:
        return None
    body = body[: member.start()] + body[member.end() :]
    operator = (
        rf"(?:(?:constexpr|inline|const|thread|device|constant|threadgroup)\s+)*{kind}\s*&\s*"
        r"operator\s*\[\s*\]\s*\(\s*(?:const\s+)?(?:metal::)?\w+\s+(\w+)\s*\)\s*"
        r"(?:(?:const|thread|device|constant|threadgroup)\s*)*"
        rf"\{{\s*return\s+{re.escape(member[1])}\s*\[\s*\1\s*\]\s*;\s*\}}"
    )
    rest, operators = re.subn(operator, "", body)
    return member[1] if operators and not rest.strip(" \t\r\n;") else None


def _unwrap(code, masked, match, member):
    name = match["name"]
    end = _closing(masked, match.end() - 1) + 1
    semicolon = re.compile(r"\s*;").match(masked, end)
    end = semicolon.end() if semicolon else end
    others = masked[: match.start()] + masked[end:]
    if re.search(rf"\b{name}\b(?!\s*<)|\b(?:struct|class)\s+{name}\s*<", others):
        # Something specializes it, or names the template itself.
        return code
    spelling = "array" if "using namespace metal" in masked else "metal::array"
    head, tail = code[: match.start()], code[end:]
    removed = "\n" * code.count("\n", match.start(), end)
    unwrapped = []
    for part in (head, tail):
        part = _without_member(part, name, member, others)
        unwrapped.append(re.sub(rf"\b{name}(?=\s*<)", spelling, part))
    return unwrapped[0] + removed + unwrapped[1]


def _without_member(part, name, member, others):
    """``part`` with ``x`` for ``x.elements``."""
    access = rf"\s*\.\s*{member}\b(?!\s*\()"
    if not re.search(rf"(?<![.\w>])\w+[\s*&]+{member}\s*[\[;=,]", others):
        return re.sub(access, "", part)
    # Another structure has a member of that name: only the variables declared with this type are arrays.
    owners = {
        declared[1]
        for declared in re.finditer(rf"\b{name}\s*<[^;{{}}()]*>\s*&?\s*(\w+)", others)
    }
    if not owners:
        return part
    names = "|".join(sorted(map(re.escape, owners)))
    return re.sub(rf"(?<![.\w])({names}){access}", r"\1", part)


def _without_copied_lists(code):
    masked = mask_comments_and_literals(code)
    removed = []
    for match in _ARRAY_TYPE.finditer(masked):
        close = _closing(masked, match.end() - 1)
        opened = re.compile(r"\s*\(\s*(?=\{)").match(masked, close + 1)
        if close < 0 or opened is None:
            continue
        inner = _closing(masked, opened.end())
        closed = re.compile(r"\s*\)").match(masked, inner + 1) if inner > 0 else None
        if closed is not None:
            removed += [masked.index("(", close + 1), closed.end() - 1]
    pieces, last = [], 0
    for position in sorted(removed):
        pieces.append(code[last:position])
        last = position + 1
    return "".join(pieces) + code[last:]
