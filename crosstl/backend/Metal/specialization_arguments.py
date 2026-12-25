"""Template arguments that an explicit specialization leaves out.

``template <> float2 from_bool(bool b)`` specializes ``template <typename T> T from_bool(bool b)`` for ``float2``: an omitted
argument is deduced from the type of the function, its result included ([temp.expl.spec]/10, [temp.deduct.decl]). Calls find
a specialization by its written arguments, and one without them was left out in a namespace, so that ``lib::conj(float2)`` ran
the primary's body. ``spell_specialization_arguments`` writes them: ``template <> float2 from_bool<float2>(bool b)``.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .call_template_deduction import (
    TemplateDeductionConflict,
    deduce_omitted_template_arguments,
)

__all__ = ["spell_specialization_arguments"]

_HEAD_RE = re.compile(r"\btemplate\s*<\s*>")
_SPECIFIER_RE = re.compile(r"\b(?:inline|static|constexpr|METAL_FUNC)\b|\[\[[^\]]*\]\]")


def spell_specialization_arguments(preprocessor: Any, code: str) -> str:
    """``code`` with the arguments of each such specialization of a free function written after its name."""

    if _HEAD_RE.search(code) is None:
        return code
    replacements = []
    templates = None
    specializations = preprocessor._find_explicit_template_function_specializations(
        code, include_namespaced=True
    )
    for specialization in specializations.values():
        if specialization["templateArgumentsExplicit"]:
            continue
        if templates is None:
            templates = preprocessor._find_template_functions(code)
        name_start, name_end = specialization["nameSpan"]
        arguments = _specialized_arguments(
            preprocessor,
            [
                template
                for template in templates
                if template.name == specialization["name"]
                and template.namespace == specialization["namespace"]
            ],
            specialization["header"][:name_start],
            specialization["parameterTypes"],
        )
        if arguments:
            offset = specialization["span"][1] - len(specialization["source"])
            spelled = f"{specialization['name']}<{', '.join(arguments)}>"
            replacements.append((offset + name_start, offset + name_end, spelled))
    return preprocessor._apply_text_replacements(code, sorted(replacements))


def _specialized_arguments(
    preprocessor: Any,
    templates: Sequence[Any],
    result: str,
    parameter_types: Sequence[str],
) -> list[str]:
    """The arguments, or [] when not exactly one of ``templates`` fits."""

    found = []
    for template in templates:
        parameters = [("type", parameter) for parameter in template.template_parameters]
        declared = preprocessor._function_parameter_type_texts(template.source)
        if len(declared) != len(parameter_types):
            continue
        name_start = template.source.rfind(
            template.name, 0, preprocessor._function_parameter_start(template.source)
        )
        try:
            bindings = deduce_omitted_template_arguments(
                parameters,
                0,
                [*declared, _SPECIFIER_RE.sub(" ", template.source[:name_start])],
                [*parameter_types, _SPECIFIER_RE.sub(" ", result)],
            )
        except TemplateDeductionConflict:
            continue
        if len(bindings) == len(parameters):
            found.append([bindings[name] for name in template.template_parameters])
    return found[0] if len(found) == 1 else []
