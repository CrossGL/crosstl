"""Alias templates that select one of the source's own types.

A header may choose a structure by a constant::

    template <bool wide> using Frag = metal::conditional_t<wide, WideFrag<8>, SmallFrag>;

``Frag<true>::load(p)`` names a member of ``WideFrag<8>``, and ``typename Frag<true>::template row_t<float>`` one of its
member types ([temp.alias]/2). ``expand_selecting_alias_templates`` writes such a reference as the ``conditional_t``
itself, which the steps after it resolve, also where the condition depends on a template parameter.

The names in the target belong to the namespace of the alias. They get its qualifier when each of them is a structure
of that namespace. Otherwise only references inside the namespace are expanded.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .trait_alias_templates import (
    TraitAliasTemplate,
    expand_trait_alias_templates,
    find_trait_alias_templates,
)

__all__ = ["expand_selecting_alias_templates"]

_SELECTION_RE = re.compile(
    r"(?:typename\s+)?(?:(?:::\s*)?metal\s*::\s*)?conditional(?P<short>_t)?\s*(?=<)"
)
_NAME_RE = re.compile(r"(?<![\w.])(?<!::)[A-Za-z_]\w*")
_WORDS = frozenset(
    {"typename", "metal", "conditional", "conditional_t", "true", "false"}
)


def expand_selecting_alias_templates(preprocessor: Any, code: str) -> str:
    """``code`` with references to alias templates of a ``conditional_t`` written as that ``conditional_t``."""

    if "conditional" not in code or "using" not in code:
        return code
    aliases = {
        name: declared
        for name, declared in find_trait_alias_templates(preprocessor, code).items()
        if all(_is_selection(preprocessor, alias.target) for alias in declared)
    }
    if not aliases:
        return code
    templates = preprocessor._find_template_structs(code)
    for template in templates:
        # An unqualified name could mean the class template as well.
        aliases.pop(template.name, None)
    owned = {(template.namespace, template.name) for template in templates}
    for struct in preprocessor._find_concrete_struct_definitions(code):
        owned.add((struct.qualified_name.rpartition("::")[0], struct.name))
    qualified = {
        name: [_qualified(preprocessor, alias, owned) for alias in declared]
        for name, declared in aliases.items()
    }
    anywhere = {
        alias
        for declared in qualified.values()
        for alias, complete in declared
        if complete
    }

    def visible(text: str):
        spans = preprocessor._find_namespace_spans(text)

        def applies(alias: TraitAliasTemplate, position: int) -> bool:
            return alias in anywhere or (
                preprocessor._namespace_at(spans, position) + "::"
            ).startswith(alias.namespace + "::")

        return applies

    return expand_trait_alias_templates(
        preprocessor,
        code,
        {
            name: [alias for alias, _ in declared]
            for name, declared in qualified.items()
        },
        visible,
    )


def _is_selection(preprocessor: Any, target: str) -> bool:
    """Whether ``target`` is a ``conditional_t<...>`` or ``conditional<...>::type`` and nothing behind it."""

    match = _SELECTION_RE.match(target)
    close = match and preprocessor._find_matching_angle(target, match.end())
    if not close:
        return False
    behind = re.sub(r"\s+", "", target[close + 1 :])
    return behind == ("" if match.group("short") else "::type")


def _qualified(preprocessor: Any, alias: TraitAliasTemplate, owned: set) -> tuple:
    """``alias`` with the qualifiers of its structures, and whether its target then reads the same everywhere."""

    if not alias.namespace:
        return alias, True
    names = {}
    for match in _NAME_RE.finditer(alias.target):
        name = match.group(0)
        if (alias.namespace, name) in owned:
            names[name] = f"{alias.namespace}::{name}"
        elif (
            name not in _WORDS
            and name not in alias.parameters
            and not preprocessor._is_metal_scalar_or_vector_type(name)
        ):
            return alias, False
        else:
            names[name] = name
    target = _NAME_RE.sub(lambda match: names[match.group(0)], alias.target)
    return replace(alias, target=target), True
