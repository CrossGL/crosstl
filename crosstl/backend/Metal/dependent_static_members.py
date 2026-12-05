"""Function templates that name a member of a dependent type, which a CrossGL generic function cannot spell.

A function template can read a static member through one of its type parameters or through the type of one of its
function parameters::

    struct Tag { static constant constexpr uint bias = 7u; };

    template <typename T>
    uint run(T tag, uint value) { return value + decltype(tag)::bias; }   // [dcl.type.decltype]

    template <typename T>
    uint scale(uint value) { return value * T::factor; }                  // [temp.dep.type]

``decltype(tag)`` and ``T`` are dependent types: the member they name is known only once ``T`` is bound
([temp.res.general]/1). A CrossGL generic function declares types, not member lookups of a type parameter, so the
generic path cannot write the body and refused the program (``Cannot materialize Metal static constant T::bias``)
even though every call binds ``T`` (#2166). The constrained call pass therefore materializes such a template as a
carrier (constrained_call_carriers.py), as it does for a result type that is a ``decltype`` of the parameters
(dependent_result_templates.py): each reachable call whose arguments deduce ``T`` gets a concrete instantiation,
where the member names a concrete struct. A call the pass cannot deduce stays with the generic path, which still
refuses the member.

The scan is textual over the template's declaration with comments and literals masked. A template is a carrier when
it names a static data member ``P::member`` of one of its type parameters ``P``, or ``decltype(operand)::member``
whose operand names one of its template or function parameters. A member type (``typename P::type``) stays with the
body-local alias resolution (generic_local_aliases.py), and a template that calls a member through a dependent
qualifier (``F::add(d, a)``) stays with the generic path, which refuses it (static_member_calls.py).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["dependent_static_member_template_names", "has_dependent_qualified_call"]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
_DECLTYPE_RE = re.compile(r"(?<![\w:.])decltype\s*\(")
# A static data member: ``::name`` that no call, template argument list or further qualification follows.
_DATA_MEMBER = r"\s*::\s*[A-Za-z_]\w*(?!\w)(?!\s*(?:[(<]|::))"
_SCOPE_RE = re.compile(_DATA_MEMBER)
_QUALIFIED_CALL_RE = re.compile(
    r"::\s*(?:template\s+)?[A-Za-z_]\w*\s*(?:<[^;{}()]*>)?\s*\("
)
_QUALIFIER_CHAIN_RE = re.compile(r"[\w\s:<>,]*$")


def has_dependent_qualified_call(text: str, parameters: Sequence[str]) -> bool:
    """Whether ``text`` calls a member through a qualifier that names one of ``parameters`` (``F::add(...)``,
    ``Tile<T>::Frag_type::add(...)``).

    Such a call is a dependent member call ([temp.dep.type]); member lowering resolves it only for a template it
    instantiates before lowering (an explicit call), and the generic path refuses it
    (static_member_calls.py), so a template that makes one is left to them.
    """

    names = set(parameters)
    if not names:
        return False
    for match in _QUALIFIED_CALL_RE.finditer(text):
        chain = _QUALIFIER_CHAIN_RE.search(text[: match.start()])
        if chain and set(_IDENTIFIER_RE.findall(chain.group(0))) & names:
            return True
    return False


def _decltype_scopes_name(preprocessor: Any, text: str, names: set[str]) -> bool:
    """Whether ``text`` has ``decltype(operand)::member`` whose operand names one of ``names``."""

    for match in _DECLTYPE_RE.finditer(text):
        if re.search(r"\btypename\s*$", text[: match.start()]):
            continue
        open_paren = match.end() - 1
        close_paren = preprocessor._find_matching_delimiter(text, open_paren, "(", ")")
        if close_paren is None or close_paren < 0:
            continue
        if _SCOPE_RE.match(text, close_paren + 1) is None:
            continue
        if set(_IDENTIFIER_RE.findall(text[open_paren + 1 : close_paren])) & names:
            return True
    return False


def _parameter_scopes(text: str, parameters: Sequence[str]) -> bool:
    """Whether ``text`` names a static data member of one of the type ``parameters`` (``P::member``, not
    ``typename P::type``)."""

    for parameter in parameters:
        pattern = rf"(?<![\w:.])(?<!typename ){re.escape(parameter)}{_DATA_MEMBER}"
        if re.search(pattern, text):
            return True
    return False


def _function_parameter_names(preprocessor: Any, header: str, name: str) -> list[str]:
    match = re.search(rf"(?<![\w.]){re.escape(name)}\s*(?:<[^(){{}};]*>)?\s*\(", header)
    if match is None:
        return []
    open_paren = match.end() - 1
    close_paren = preprocessor._find_matching_delimiter(header, open_paren, "(", ")")
    if close_paren is None or close_paren < 0:
        return []
    return list(
        preprocessor._parameter_identifier_names(header[open_paren + 1 : close_paren])
    )


def dependent_static_member_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that name a member of a dependent type."""

    if not templates or "::" not in code:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    names: set[str] = set()
    for template in templates:
        parameters = [
            parameter
            for parameter in template.template_parameters
            if parameter not in template.template_parameter_types
        ]
        declaration_start = template.span[1] - len(template.source)
        text = masked[declaration_start : template.span[1]]
        if "::" not in text:
            continue
        if _parameter_scopes(text, parameters):
            names.add(template.name)
            continue
        if "decltype" not in text:
            continue
        header = masked[declaration_start : template.body_start]
        function_parameters = _function_parameter_names(
            preprocessor, header, template.name
        )
        if _decltype_scopes_name(
            preprocessor, text, {*template.template_parameters, *function_parameters}
        ):
            names.add(template.name)
    return {
        template.name
        for template in templates
        if template.name in names
        and not has_dependent_qualified_call(
            masked[template.span[1] - len(template.source) : template.span[1]],
            template.template_parameters,
        )
    }
