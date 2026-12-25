"""Instantiate the function templates that lowered struct members pass by name.

``greatest<T>`` in ``At<T>::bin(o, at, v, greatest<T>)`` names a specialization once a struct specialization makes ``T``
concrete ([temp.inst]). The project pipeline lowers the members of such a struct after it has instantiated the explicit
template calls, and the helpers it instantiates from then on are the called ones: ``greatest<float>`` stayed a
template-id, and the importer found no function of that name.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from .function_arguments import names_function_argument
from .name_patterns import any_name

__all__ = ["materialize_passed_functions"]


def _passed_names(
    preprocessor: Any, source: str, names: Collection[str], template_spans: list[Any]
) -> set[str]:
    """The templates of ``names`` that code outside of a template passes by name."""
    masked = preprocessor._mask_comments_and_literals(source)
    passed = set()
    pattern = rf"\b({any_name(sorted(names))})\s*(?=<)"
    for match in re.finditer(pattern, masked):
        if (
            match.group(1) in passed
            or preprocessor._containing_span(match.start(), template_spans) is not None
        ):
            continue
        end = preprocessor._find_matching_angle(masked, match.end())
        if end is None:
            continue
        following = re.compile(r"\s*").match(masked, end + 1).end()
        start = preprocessor._scoped_identifier_start(masked, match.start())
        if names_function_argument(masked, start, following):
            passed.add(match.group(1))
    return passed


def materialize_passed_functions(
    preprocessor: Any,
    source: str,
    known: Mapping[tuple[str, tuple[str, ...]], str],
    *,
    excluded: Collection[str],
    work_budget: Any = None,
) -> str:
    """``source`` with a function for each template-id that it passes by name.

    ``known`` names the specializations that earlier passes wrote, and ``excluded`` the templates whose name alone does
    not select one.
    """
    names = {
        template.name for template in preprocessor._find_template_functions(source)
    }
    selectable = names - set(excluded)
    if not selectable:
        return source
    spans = preprocessor._find_template_declaration_spans(source)
    passed = _passed_names(preprocessor, source, selectable, spans)
    if not passed:
        return source
    defined = {
        function.name
        for function in preprocessor._find_non_template_function_definitions(
            source, spans
        )
    }
    return preprocessor._materialize_explicit_template_function_calls(
        source,
        work_budget=work_budget,
        materialized_names={
            key: name for key, name in known.items() if name in defined
        },
        excluded_template_names=names - passed,
    )
