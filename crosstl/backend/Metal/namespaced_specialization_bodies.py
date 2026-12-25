"""Explicit specializations of function templates declared in a namespace.

``template <> float2 conj<float2>(float2 a)`` replaces the body of ``template <typename T> T conj(T a)`` for ``float2``
([temp.expl.spec]/12). The materializer selects a specialization of a global template by its name, but the ones in a
namespace were left out, so that ``lib::conj<float2>(x)`` ran the body of the primary. ``record_namespaced_specializations``
notes them before anything is instantiated, and ``namespaced_specialization_body`` gives the body for an instantiation.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from .builtin_type_spellings import one_word_integer_types

__all__ = [
    "namespaced_specialization_body",
    "record_namespaced_specializations",
]


def record_namespaced_specializations(preprocessor: Any, code: str) -> None:
    """Note each specialization of ``code`` in a namespace, by the qualified name of its primary."""
    recorded: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if re.search(r"\btemplate\s*<\s*>", code) is not None:
        found = preprocessor._find_explicit_template_function_specializations(
            code, include_namespaced=True
        )
        for specialization in found.values():
            if specialization["namespace"] and specialization["arguments"]:
                owner = (specialization["namespace"], specialization["name"])
                recorded.setdefault(owner, []).append(specialization)
    preprocessor._namespaced_specializations = recorded
    if recorded:
        preprocessor._sole_specialized_primaries = {
            owner
            for owner, count in Counter(
                (template.namespace, template.name)
                for template in preprocessor._find_template_functions(code)
            ).items()
            if count == 1
        }


def namespaced_specialization_body(
    preprocessor: Any, template: Any, arguments: Sequence[str], identifier: str
) -> str | None:
    """The function ``identifier`` for ``template`` with ``arguments`` when a specialization replaces its body."""
    owner = (template.namespace, template.name)
    candidates = preprocessor._namespaced_specializations.get(owner)
    if not candidates:
        return None
    key = preprocessor._template_specialization_key(template.name, list(arguments))
    bindings = dict(zip(template.template_parameters, arguments))
    declared = _signature(
        preprocessor,
        [
            preprocessor._replace_identifiers(parameter, bindings)
            for parameter in preprocessor._function_parameter_type_texts(
                template.source
            )
        ],
    )
    for specialization in candidates:
        if specialization["arguments"] != tuple(key[1]):
            continue
        # Overloaded primaries may be specialized for the same arguments, and then the parameters tell which is meant.
        if (
            owner in preprocessor._sole_specialized_primaries
            or _signature(preprocessor, specialization["parameterTypes"]) == declared
        ):
            return preprocessor._materialize_explicit_template_function_specialization(
                specialization, identifier
            )
    return None


def _signature(preprocessor: Any, parameter_types: Sequence[str]) -> list[list[str]]:
    """Parameter types as words, in any order of the qualifiers and without the ``const`` of a value parameter."""
    signature = []
    for parameter in parameter_types:
        text = one_word_integer_types(
            preprocessor._normalize_template_argument_text(parameter)
        )
        words = sorted(re.findall(r"[\w:]+|[^\w\s]", text))
        if not {"*", "&"} & set(words):
            words = [word for word in words if word != "const"]
        signature.append(words)
    return signature
