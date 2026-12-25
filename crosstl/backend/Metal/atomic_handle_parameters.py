"""Function templates that deduce a pointer: one an atomic function takes, or one their body reads through.

A helper can leave the address space of its counter to its caller::

    template <typename Counter>
    uint bump(Counter counter) { return atomic_fetch_add_explicit(counter, 1, memory_order_relaxed); }

    bump(&device_counters[1]);
    bump(threadgroup_counter);

``Counter`` stands for ``device atomic_uint*`` in one call and ``threadgroup atomic_uint*`` in the other. A generic
CrossGL function has no address spaces, so its body cannot name the memory the operation changes. The constrained call
pass therefore materializes such a template as a carrier (constrained_call_carriers.py), as it does for a template
that deduces a struct instance (struct_instance_parameters.py).

``W out`` in ``template <int N, typename W> void decode(device const uchar* in, W out) { out[i] = ...; }`` is the same:
MLX passes it threadgroup memory in one kernel and a local array in another.

The scan is textual, with comments and literals masked: a template is a carrier when a parameter declared with a bare
template parameter, by value, is an argument of a Metal ``atomic_*`` function in its body, or is subscripted or dereferenced there. ``const C counter`` and
``thread C& counter`` stay with the generic path: writing the pointer in place of ``C`` there would qualify the
pointed-to atomic, not the pointer.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .struct_instance_parameters import template_parameter_list

__all__ = [
    "atomic_handle_template_names",
    "is_library_atomic_type",
    "open_pointer_template_names",
]

# MSL 4, section 2.6: the atomic aliases, and atomic<T> over the same scalars.
_LIBRARY_ATOMIC_TYPE = re.compile(
    r"(?:::)?(?:metal\s*::\s*)?"
    r"(?:atomic_(?:int|uint|bool|ulong|float)|atomic\s*<\s*(?:int|uint|bool|ulong|float)\s*>)"
)

_ATOMIC_CALL = re.compile(
    r"(?<![\w.])(?:::)?(?:metal\s*::\s*)?atomic_\w+\s*\(\s*(?P<handle>[A-Za-z_]\w*)\b"
)


# `out[i]`, `out->x` and a `*out` that is no product.
_POINTER_USE = re.compile(
    r"(?<![\w.])(?<!->)(?P<read>[A-Za-z_]\w*)\s*(?:\[|->)"
    r"|(?:[=(,;{}\[&|+\-/%<>!~?:]|\breturn)\s*\*\s*(?P<target>[A-Za-z_]\w*)"
)


def is_library_atomic_type(type_name: str) -> bool:
    """Whether ``type_name`` spells an atomic type of the Metal library."""
    return _LIBRARY_ATOMIC_TYPE.fullmatch(type_name.strip()) is not None


def atomic_handle_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that pass a parameter of open type to an atomic function."""
    if not templates or "atomic_" not in code:
        return set()
    return _templates_using_parameter(preprocessor, code, templates, _ATOMIC_CALL)


def open_pointer_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that read or write through a parameter of open type."""
    return _templates_using_parameter(preprocessor, code, templates, _POINTER_USE)


def _templates_using_parameter(
    preprocessor: Any, code: str, templates: Sequence[Any], use: re.Pattern[str]
) -> set[str]:
    masked = preprocessor._mask_comments_and_literals(code)
    names: set[str] = set()
    for template in templates:
        parameters = [name for name in template.template_parameters if name]
        body = masked[template.body_start : template.span[1]]
        used = {name for match in use.finditer(body) for name in match.groups() if name}
        if not parameters or not used:
            continue
        header = masked[template.span[1] - len(template.source) : template.body_start]
        declared = re.compile(
            r"(?:"
            + "|".join(re.escape(name) for name in parameters)
            + r")(?:\s+const)?\s+(?P<name>[A-Za-z_]\w*)"
        )
        for parameter in preprocessor._split_top_level_commas(
            template_parameter_list(preprocessor, header, template.name) or ""
        ):
            match = declared.fullmatch(parameter.strip())
            if match is not None and match.group("name") in used:
                names.add(template.name)
                break
    return names
