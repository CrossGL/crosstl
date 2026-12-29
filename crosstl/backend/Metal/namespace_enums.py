"""Enumerations of a namespace, named through it.

::

    namespace ops { enum Mode { Sum = 1, Max }; enum class Kind : uchar { Row, Column }; }

    ops::Mode mode = ops::Max;                    Mode mode = Mode::Max;
    if (kind == ops::Kind::Row) { ... }           if (kind == Kind::Row) { ... }

CrossGL has one global scope, and the importer declares every enumeration there. It knew ``Mode::Max`` and a bare
``Max``, but ``ops::Max`` and ``ops::Kind::Row`` named nothing in the output. :func:`unqualified_enumerations` writes
such a name without its namespace. Enumerations of one name have been told apart before (:mod:`.struct_homonyms`),
and one whose name another declaration has too keeps its qualifier.
"""

from __future__ import annotations

import re

from .enum_declarations import namespace_enums
from .name_patterns import any_name
from .struct_homonyms import _qualifier, _Scopes
from .text_scanners import mask_comments_and_literals

__all__ = ["unqualified_enumerations"]

_IDENT = r"[A-Za-z_]\w*"


def unqualified_enumerations(code: str) -> str:
    """``code`` with the enumerations of its namespaces, and their enumerators, named without the namespace."""
    if "namespace" not in code or "enum" not in code:
        return code
    masked = mask_comments_and_literals(code)
    scopes = _Scopes(masked)
    spellings = {}
    for enum in namespace_enums(masked, scopes):
        if not enum.namespace:
            continue
        names = {enum.name: enum.name} if enum.name else {}
        if not enum.scoped:
            owner = f"{enum.name}::" if enum.name else ""
            names.update((name, owner + name) for name in enum.enumerators)
        for name, spelling in names.items():
            spellings.setdefault(name, {})[enum.namespace] = spelling
    spellings = {
        name: namespaces
        for name, namespaces in spellings.items()
        if not _is_declared(masked, name, "::" in next(iter(namespaces.values())))
        and len(namespaces) == 1
    }
    if not spellings:
        return code
    edits = []
    for match in re.finditer(rf"::\s*(?P<name>{any_name(spellings)})(?!\w)", masked):
        qualifier, _qualified = _qualifier(masked, match.start("name"))
        if not qualifier:
            continue
        origin = scopes.namespace_at(match.start())
        namespace = scopes.resolve(qualifier, origin)
        spelling = spellings[match["name"]].get(namespace)
        if spelling is not None:
            start = _qualifier_start(masked, match.start())
            edits.append((start, match.end(), spelling))
    for start, end, spelling in reversed(edits):
        code = code[:start] + spelling + code[end:]
    return code


def _is_declared(masked, name, qualified):
    """Whether something else than an enumeration is called ``name``, where the new spelling could mean it."""
    if qualified:
        return False
    declared = rf"\b(?!(?:return|else|case|class|struct|enum)\b){_IDENT}[\s*&]+{name}\s*[=;,)\[({{]"
    return re.search(declared, masked) is not None


def _qualifier_start(masked, end):
    """Where the path ``::a::b`` that ends at ``end`` starts."""
    path = re.search(
        rf"(?:(?<!\w)|::\s*)(?:{_IDENT}\s*::\s*)*{_IDENT}\s*\Z",
        masked[max(0, end - 500) : end],
    )
    return end - len(path.group())
