"""Member types of explicit struct specializations, named by their type.

A trait struct picks a type per template argument::

    template <typename T> struct key_of { using type = uint; };
    template <> struct key_of<half> { using type = ushort; };

    init<typename key_of<T>::type>(descending)

The struct-template pass replaces ``typename key_of<float>::type`` with ``uint`` when it instantiates the primary
template. An explicit specialization is a struct of the source already ([temp.expl.spec]/1), which that pass leaves
alone, so ``typename key_of<half>::type`` stayed as text: a constraint over it could not be decided, and an expression
such as ``typename key_of<half>::type(0)`` is no expression the parser reads. This pass replaces the name of a member
type whose target is a built-in scalar, vector or matrix type, or a structure that the file declares once and outside of
any other scope: ``tag(v, typename choose<(N > 4)>::type())`` picks an overload by such a structure. Any other target
needs the lookup of its scope and is left to the passes that have it.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .builtin_type_spellings import canonical_vector_types
from .name_patterns import any_name

__all__ = ["resolve_explicit_specialization_aliases"]

_SPECIALIZATION_RE = re.compile(
    r"\btemplate\s*<\s*>\s*(?:struct|class)\s+([A-Za-z_]\w*)\s*<"
)
_BUILTIN_TYPE = (
    r"(?:(?:bool|char|uchar|short|ushort|int|uint|long|ulong|half|float|bfloat)[2-4]?"
    r"|u?int(?:8|16|32|64)_t|size_t|ptrdiff_t"
    r"|vec\s*<\s*(?:half|float|bfloat|u?(?:char|short|int|long))\s*,\s*[2-4]\s*>"
    r"|(?:float|half)[2-4]x[2-4]|simdgroup_b?(?:float|half)8x8"
    r"|simdgroup_matrix\s*<\s*(?:float|half|bfloat)\s*,\s*8\s*,\s*8\s*>)"
)
_TARGET = rf"(?:(?:::\s*)?metal\s*::\s*)?{_BUILTIN_TYPE}|[A-Za-z_]\w*"
_MEMBER_ALIAS_RE = re.compile(
    rf"\busing\s+(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<target>{_TARGET})\s*;"
    rf"|\btypedef\s+(?:(?:struct|class)\s+)?(?P<old_target>{_TARGET})\s+(?P<old_name>[A-Za-z_]\w*)\s*;"
)
_BUILTIN_RE = re.compile(rf"(?:(?:::\s*)?metal\s*::\s*)?({_BUILTIN_TYPE})")
_STRUCTURE_RE = re.compile(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*(?:\{|:(?!:))")
_DECLARATION_START_RE = re.compile(r"(?:\A|[;}])\s*\Z")
_SCOPE = (
    r"(?:(?!(?:constant|const|device|thread|threadgroup|typename|volatile|return)\b)"
    r"[A-Za-z_]\w*\s*::\s*)*"
)
_MEMBER_RE = re.compile(r"\s*::\s*([A-Za-z_]\w*)\b(?!\s*(?:::|<))")


def _named_type(target: str, structures: set[str]) -> str | None:
    """The type that the ``target`` of a member alias names, or ``None`` when its scope decides."""
    builtin = _BUILTIN_RE.fullmatch(target)
    if builtin:
        return canonical_vector_types(builtin.group(1))
    return target if target in structures else None


def _file_structures(masked: str, names: set[str]) -> set[str]:
    """Those of ``names`` that mean one structure everywhere: declared once, outside of any scope, and not a template."""
    declared: dict[str, list[int]] = {}
    for match in _STRUCTURE_RE.finditer(masked):
        if match.group(1) in names:
            declared.setdefault(match.group(1), []).append(match.start())
    return {
        name
        for name, starts in declared.items()
        if len(starts) == 1
        and masked.count("{", 0, starts[0]) == masked.count("}", 0, starts[0])
        and _DECLARATION_START_RE.search(masked, 0, starts[0])
        and not re.search(
            rf"\busing\s+{name}\s*=|\b(?:typename|class)\s+{name}\s*[,>=]"
            rf"|\btypedef\b[^;{{}}]*\b{name}\s*;",
            masked,
        )
    }


def _specialization_aliases(preprocessor: Any, masked: str) -> dict[Any, dict]:
    """``{key: {member: type}}`` of the explicit specializations, without those declared in two scopes."""

    aliases: dict[Any, dict | None] = {}
    for match in _SPECIALIZATION_RE.finditer(masked):
        angle_end = preprocessor._find_matching_angle(masked, match.end() - 1)
        if angle_end is None:
            continue
        brace = masked.find("{", angle_end)
        if brace < 0 or ";" in masked[angle_end:brace]:
            continue
        close = preprocessor._find_matching_delimiter(masked, brace, "{", "}")
        if close is None or close < 0:
            continue
        key = preprocessor._struct_specialization_comparison_key(
            match.group(1),
            preprocessor._split_top_level_commas(masked[match.end() : angle_end]),
        )
        if key in aliases:
            aliases[key] = None
            continue
        body = masked[brace + 1 : close]
        aliases[key] = {
            alias.group("name")
            or alias.group("old_name"): (
                alias.group("target") or alias.group("old_target")
            )
            for alias in _MEMBER_ALIAS_RE.finditer(body)
            if body.count("{", 0, alias.start()) == body.count("}", 0, alias.start())
        }
    structures = {
        target
        for members in aliases.values()
        for target in (members or {}).values()
        if not _BUILTIN_RE.fullmatch(target)
    }
    structures = _file_structures(masked, structures) if structures else structures
    for key, members in aliases.items():
        aliases[key] = {
            name: found
            for name, target in (members or {}).items()
            if (found := _named_type(target, structures)) is not None
        }
    if not any(aliases.values()):
        return {}
    # Two namespaces can define templates with the same unqualified name.
    # Count primary definitions once for all specializations in this source.
    definitions = Counter(_STRUCTURE_RE.findall(masked))
    return {
        key: members
        for key, members in aliases.items()
        if members and definitions[key[0]] <= 1
    }


def resolve_explicit_specialization_aliases(preprocessor: Any, code: str) -> str:
    """``code`` with each ``typename S<args>::member`` of an explicit specialization spelled as its built-in type."""

    if _SPECIALIZATION_RE.search(code) is None:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    aliases = _specialization_aliases(preprocessor, masked)
    if not aliases:
        return code
    names = any_name(sorted({name for name, _arguments in aliases}))
    replacements = []
    qualified = re.compile(
        rf"(?<![\w:.])(?:typename\s+)?(?:(?:::\s*)?{_SCOPE})({names})\s*<",
        re.ASCII,
    )
    # First find a possible template name. Its qualifiers cannot cross a
    # semicolon or the opening angle of a previous candidate. Searching the
    # original text keeps the left boundary and replacement offsets intact.
    previous = 0
    for candidate in re.finditer(rf"(?:{names})\s*<", masked, re.ASCII):
        start = masked.rfind(";", previous, candidate.start()) + 1
        match = qualified.search(masked, max(previous, start), candidate.end())
        previous = candidate.end()
        if match is None:
            continue
        angle_end = preprocessor._find_matching_angle(masked, match.end() - 1)
        if angle_end is None:
            continue
        member = _MEMBER_RE.match(masked, angle_end + 1)
        if member is None:
            continue
        key = preprocessor._struct_specialization_comparison_key(
            match.group(1),
            preprocessor._split_top_level_commas(masked[match.end() : angle_end]),
        )
        target = aliases.get(key, {}).get(member.group(1))
        if target is not None:
            replacements.append((match.start(), member.end(), target))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
