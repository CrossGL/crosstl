"""Function templates with a type in their body that only an instantiation can declare.

One defines a local structure or union over its own template parameters::

    template <typename T>
    void add_packed(device atomic<uint>* data, long offset, T value) {
      constexpr auto lanes = sizeof(uint) / sizeof(T);
      union { uint word; T lane[lanes]; } bits;
      ...
    }

CrossGL declares aggregates at module scope, where ``T`` has no meaning, so a generic function cannot carry ``bits``.
The constrained call pass therefore materializes such a template as a carrier (constrained_call_carriers.py): each
instantiation defines its own union of concrete members ([temp.inst]/1), which is then moved out like that of any
other function.

A body that subscripts or sizes a vector by a template parameter, ``vec<T, N> v; v[i] = ...``, is another: CrossGL
vectors have a fixed width. So is one that names ``matrix<T, 3, 2>`` at a parameter (matrix_template_types.py).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["dependent_vector_template_names", "local_aggregate_template_names"]

_AGGREGATE_RE = re.compile(r"\b(?:struct|class|union)\b[^;{}()]*\{")
_VECTOR_WIDTH_RE = re.compile(r"\bvec\s*<[^<>;{}]*,\s*([A-Za-z_]\w*)\s*>")
_MATRIX_RE = re.compile(r"\bmatrix\s*<([^<>;{}]*)>")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")


def local_aggregate_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` with a local aggregate that names one of their parameters."""

    if not any(
        keyword in template.source
        for template in templates
        for keyword in ("struct", "class", "union")
    ):
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    names: set[str] = set()
    for template in templates:
        parameters = {name for name in template.template_parameters if name}
        for match in _AGGREGATE_RE.finditer(
            masked, template.body_start, template.span[1]
        ):
            opening = match.end() - 1
            closing = preprocessor._find_matching_delimiter(masked, opening, "{", "}")
            if closing is None or closing < 0:
                continue
            if parameters & set(_IDENTIFIER_RE.findall(masked[opening:closing])):
                names.add(template.name)
                break
        if "matrix" in template.source and any(
            not parameters.isdisjoint(_IDENTIFIER_RE.findall(match.group(1)))
            for match in _MATRIX_RE.finditer(template.source)
        ):
            names.add(template.name)
    return names


def dependent_vector_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that name a vector whose width is one of their parameters, or a matrix at one."""

    names: set[str] = set()
    for template in templates:
        parameters = set(filter(None, template.template_parameters))
        for match in _VECTOR_WIDTH_RE.finditer(template.source):
            if match.group(1) in parameters:
                names.add(template.name)
                break
        if "matrix" in template.source and any(
            not parameters.isdisjoint(_IDENTIFIER_RE.findall(match.group(1)))
            for match in _MATRIX_RE.finditer(template.source)
        ):
            names.add(template.name)
    return names
