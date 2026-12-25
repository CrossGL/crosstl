"""Alias templates for library templates.

A library may re-export Metal's class templates under its own namespace::

    namespace lib { template <typename T, unsigned N> using array = ::metal::array<T, N>; }

    template <typename T, size_t N> vec<T, N> to_vec(constant lib::array<T, N>& a);

``lib::array<long, 4>`` and ``metal::array<long, 4>`` are one type ([temp.alias]/2), and a call deduces ``T`` and
``N`` through either spelling. Template argument deduction in the importer compares spellings, so
``expand_library_alias_templates`` writes every reference as the library template it names, before templates are
materialized.

Only an alias whose target is one library template with its own parameters or literals as arguments is expanded. An
alias that shares its name with a class template of the source is left alone, since an unqualified name could mean
either.
"""

from __future__ import annotations

import re
from typing import Any

from .trait_alias_templates import (
    expand_trait_alias_templates,
    find_trait_alias_templates,
)

__all__ = ["expand_library_alias_templates", "without_library_template_qualifier"]

# `device::metal::atomic<uint>*` is how a normalized spelling writes `device ::metal::atomic<uint>*`.
_LIBRARY_QUALIFIER_RE = re.compile(
    r"(?:(?<![\w:])|\b(?P<keyword>constant|const|device|thread|threadgroup|volatile)\s*(?=::))"
    r"(?:::\s*)?metal\s*::\s*(?=(?:array|vec|matrix|atomic)\s*<)"
)

_LIBRARY_TARGET_RE = re.compile(
    r"::\s*metal\s*::\s*(?:array|vec|matrix|atomic)\s*<\s*\w+(?:\s*,\s*\w+)*\s*>"
)


def expand_library_alias_templates(preprocessor: Any, code: str) -> str:
    """Return ``code`` with references to alias templates of library templates expanded."""

    if "using" not in code or not _LIBRARY_TARGET_RE.search(code):
        return code
    aliases = {
        name: declared
        for name, declared in find_trait_alias_templates(preprocessor, code).items()
        if all(_LIBRARY_TARGET_RE.fullmatch(alias.target) for alias in declared)
    }
    if not aliases:
        return code
    class_templates = {
        template.name for template in preprocessor._find_template_structs(code)
    }
    for name in class_templates & set(aliases):
        del aliases[name]
    return expand_trait_alias_templates(preprocessor, code, aliases)


def without_library_template_qualifier(text: str, *, outermost: bool = False) -> str:
    """``text`` with ``metal::array<...>`` and its siblings written unqualified, as deduction compares them.

    With ``outermost`` template arguments keep their spelling.
    """

    if "metal" not in text:
        return text
    if outermost:
        name, separator, arguments = text.partition("<")
        return without_library_template_qualifier(name + separator) + arguments
    return _LIBRARY_QUALIFIER_RE.sub(
        lambda match: f"{match.group('keyword')} " if match.group("keyword") else "",
        text,
    )
