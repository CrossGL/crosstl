"""Functions that are no templates and share their name with a template.

A program gives a template a function of its own for one type::

    template <typename T> T magnitude(T x) { return x < 0 ? -x : x; }
    float magnitude(Complex x) { return length(float2(x.real, x.imag)); }

A call that both take equally well calls the function ([over.match.best]/2.4), so the template is not instantiated
for it. :meth:`DeclaredOverloads.outrank` proves that in two cases: the function has the parameters of the template's
instantiation, or it takes every argument by value as its own type. In all other cases the template stays the choice,
as for ``magnitude(half)``, which would have to be converted for a ``float`` parameter.
"""

from __future__ import annotations

import re
from typing import Any, Collection, Mapping, Sequence

from .builtin_type_spellings import canonical_builtin_type
from .free_template_overloads import _parameter_types, _parenthesized
from .overload_precedence import exact_declaration_outranks

__all__ = ["DeclaredOverloads", "declared_overload_results"]


def _with_template_names(pre: Any, kind: str) -> str:
    """``kind`` with ``Pair<float>`` for ``Pair_float``, which a structure's instance is called once it is written."""

    def template_id(name: re.Match) -> str:
        instance = pre._materialized_struct_specializations.get(name.group())
        if instance is None:
            return name.group()
        template, arguments = instance
        written = ", ".join(_with_template_names(pre, str(item)) for item in arguments)
        return f"{template}<{written}>"

    return re.sub(r"\b[A-Za-z_]\w*", template_id, kind)


def _taken(pre: Any, kind: str) -> str:
    """The type of the argument that a parameter of type ``kind`` takes without a conversion."""
    kind = canonical_builtin_type(_with_template_names(pre, kind).strip())
    if "*" not in kind and not re.search(r"\b(?:device|constant|threadgroup)\b", kind):
        kind = re.sub(r"\b(?:const|thread|volatile)\b|&", "", kind)
    return re.sub(r"\s*([<>,*&])\s*", r"\1", kind).strip()


def _signature(pre: Any, source: str, function: Any) -> tuple[str, ...] | None:
    """The parameter types of ``function``."""
    header = source[function.span[0] : function.body_span[0]]
    opening = re.search(rf"\b{re.escape(function.name)}\s*\(", header)
    parameters = (
        None if opening is None else _parenthesized(pre, header, opening.end() - 1)
    )
    return None if parameters is None else _parameter_types(pre, parameters)


def _namespace_at(namespaces: Sequence[tuple[int, int, str]], position: int) -> str:
    around = [
        (start, name) for start, end, name in namespaces if start <= position < end
    ]
    return max(around)[1] if around else ""


def declared_overload_results(
    pre: Any,
    source: str,
    definitions: Mapping[str, Sequence[tuple[Any, str | None]]],
    templates: Mapping[str, Sequence[Any]],
) -> dict[str, list[tuple[tuple[str, ...], str]]]:
    """The parameter types and the return type of each of ``definitions``: functions and their return types, by name.

    A name that functions or templates of two namespaces share is left out: its calls would need name lookup.
    """
    if not definitions:
        return {}
    namespaces = pre._find_namespace_spans(source)
    code = pre._mask_comments_and_literals(source)
    results: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for name, functions in definitions.items():
        owners = {
            _namespace_at(namespaces, item.span[0]) for item, _result in functions
        }
        owners |= {template.namespace or "" for template in templates.get(name, ())}
        if len(owners) != 1:
            continue
        overloads = []
        for function, result in functions:
            signature = _signature(pre, code, function)
            if signature is None or not result:
                break
            overloads.append((signature, result))
        else:
            results[name] = overloads
    return results


class DeclaredOverloads:
    """The functions of ``source`` outside of templates that have one of ``names``.

    ``chosen`` lists their names, once for each call that :meth:`outrank` gave to them.
    """

    def __init__(
        self,
        pre: Any,
        source: str,
        template_spans: Sequence[tuple[int, int]],
        names: Collection[str],
    ) -> None:
        self.pre = pre
        self.chosen: list[str] = []
        self.signatures: dict[tuple[str, str], list[tuple[str, ...]]] = {}
        namespaces = pre._find_namespace_spans(source)
        code = pre._mask_comments_and_literals(source)
        for function in pre._find_non_template_function_definitions(
            source, list(template_spans)
        ):
            if function.name not in names or function.is_entry:
                continue
            signature = _signature(pre, code, function)
            if signature is not None:
                namespace = _namespace_at(namespaces, function.span[0])
                self.signatures.setdefault((namespace, function.name), []).append(
                    signature
                )

    def outrank(
        self,
        template: Any,
        arguments: Sequence[str],
        parameters: Sequence[tuple[str, str, bool]],
        argument_types: Sequence[str | None],
    ) -> bool:
        """Whether a call with ``argument_types`` calls a function instead of ``template`` with ``arguments``."""
        signatures = self.signatures.get((template.namespace or "", template.name))
        if not signatures:
            return False
        bindings = dict(zip(template.template_parameters, arguments))
        substituted = [
            f"{self.pre._replace_identifiers(kind, bindings)} {name or 'unnamed'}"
            for kind, name, _variadic in parameters
        ]
        instantiated = [
            _taken(self.pre, kind)
            for kind in _parameter_types(self.pre, ", ".join(substituted))
        ]
        outranks = any(
            [_taken(self.pre, kind) for kind in signature] == instantiated
            or (
                len(signature) == len(argument_types)
                and exact_declaration_outranks(self.pre, argument_types, signature)
            )
            for signature in signatures
        )
        if outranks:
            self.chosen.append(template.name)
        return outranks
