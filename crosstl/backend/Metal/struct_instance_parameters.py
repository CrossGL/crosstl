"""Function templates whose parameters deduce a template argument from a struct template instance.

A helper template can take a struct template instance whose arguments it deduces::

    template <typename T, int N> struct Tile { T values[N]; };

    template <typename T>
    void fill(thread Tile<T, 2>& tile) { for (int i = 0; i < 2; i++) tile.values[i] = T(i); }

    kernel void k(...) { Tile<float, 2> tile; fill(tile); ... }

The struct-template pass materializes each instance the source uses as a concrete struct (``Tile_float_2``), so the
call's argument names that struct while the generic CrossGL function still declares ``Tile<T, 2>``. A generator
that deduces ``T`` from the argument type has nothing to match, and the Metal generator refused the call
(``cannot infer concrete template arguments for generic function 'fill'``, #2265). The constrained call pass
therefore materializes such a template as a carrier (constrained_call_carriers.py), as it does for a struct template
with member functions (method_struct_carriers.py): each reachable call whose arguments deduce ``T``
([temp.deduct.call]/4) gets a concrete instantiation over ``Tile<float, 2>``, which the struct-template pass
materializes as the same ``Tile_float_2``. A call the pass cannot deduce stays with the generic path.

A result such as ``Tile<T, N> load(device const T* data)`` needs the same: a target's struct has a concrete name.

The scan is textual over the template's declaration with comments and literals masked: a template is a carrier when
its result or a parameter names a struct template of the source with an argument list that mentions one of its
template parameters, unless it calls a member through a dependent qualifier (``Tile<T>::Frag_type::add(...)``),
which the generic path refuses (static_member_calls.py).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .dependent_static_members import has_dependent_qualified_call

__all__ = ["struct_instance_parameter_template_names", "template_parameter_list"]


def template_parameter_list(preprocessor: Any, header: str, name: str) -> str | None:
    """The text between the parentheses of the function ``name`` that ``header`` declares."""
    match = re.search(rf"(?<![\w.]){re.escape(name)}\s*(?:<[^(){{}};]*>)?\s*\(", header)
    if match is None:
        return None
    open_paren = match.end() - 1
    close_paren = preprocessor._find_matching_delimiter(header, open_paren, "(", ")")
    if close_paren is None or close_paren < 0:
        return None
    return header[open_paren + 1 : close_paren]


def struct_instance_parameter_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` with a parameter of a struct template instance over their own
    template parameters."""

    if not templates or "<" not in code:
        return set()
    struct_names = sorted(
        {
            template_struct.name
            for template_struct in preprocessor._find_template_structs(code)
            if not template_struct.is_forward_declaration
        }
    )
    if not struct_names:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    use_re = re.compile(
        r"(?<![\w.])(?<!(?<!:)metal::)("
        + "|".join(re.escape(name) for name in struct_names)
        + r")\s*<"
    )
    names: set[str] = set()
    for template in templates:
        parameters = [name for name in template.template_parameters if name]
        if not parameters:
            continue
        parameter_re = re.compile(
            r"\b(?:" + "|".join(re.escape(name) for name in parameters) + r")\b"
        )
        declaration_start = template.span[1] - len(template.source)
        header = masked[declaration_start : template.body_start]
        parameter_list = template_parameter_list(preprocessor, header, template.name)
        if parameter_list is None:
            continue
        for use in use_re.finditer(header):
            opening = use.end() - 1
            closing = preprocessor._find_matching_angle(header, opening)
            if closing is None:
                continue
            if parameter_re.search(header, opening + 1, closing):
                text = masked[declaration_start : template.span[1]]
                if not has_dependent_qualified_call(text, parameters):
                    names.add(template.name)
                break
    return names
