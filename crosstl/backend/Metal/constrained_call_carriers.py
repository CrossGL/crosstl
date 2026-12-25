"""Unconstrained templates the constrained call pass must instantiate itself.

The constrained call pass binds calls in reachable concrete bodies to the ``enable_if``-constrained template that
overload resolution selects, and then removes the templates it consulted. A call in the body of an unconstrained
template, such as ``max(a, b)`` in::

    template <typename T> T wrap(T a, T b) { return max(a, b); }

has dependent argument types, so the pass cannot bind it where it stands. Left to the CrossGL generic path, an
instantiation ``wrap<float>`` would call whichever ``max`` the target resolves, typically the Metal standard
library function of that name, whose semantics differ from the source's constrained template.

Such a template is a carrier: the pass materializes its reachable calls like those of a constrained template whose
every constraint holds, and binds the calls in each materialized body. A template whose body calls a carrier is a
carrier too.

A template whose result type the generic path cannot carry is a carrier as well, whatever its body calls
(dependent_result_templates.py).

Only an unambiguous template can be a carrier: no constrained template and no concrete overload share its name, and
it is the only free function template of that name, or it is a carrier by itself and the templates of the name have no
constraints, so that the argument count, deduction or partial ordering (overload_partial_order.py) selects one of them.
A concrete overload is no obstacle to a template that is a carrier by itself and takes ``Pair<T>``: ``shift(Pair<T>)``
beside ``shift(long)`` binds only an argument that is a ``Pair``, and other calls keep the concrete function.
Anything else stays with the generic path, as before.
"""

import re
from typing import AbstractSet, Any, Iterable, List, Sequence, Set

IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")

__all__ = ["constrained_call_carriers"]


def _told_apart_by_argument_count(preprocessor: Any, templates: Sequence[Any]) -> bool:
    counts = set()
    for template in templates:
        text = preprocessor._template_function_parameter_text(template)
        if text is None or "=" in text or "..." in text:
            return False
        counts.add(len(preprocessor._split_top_level_commas(text)))
    return len(counts) == len(templates)


def _takes_a_template_id(preprocessor: Any, template: Any) -> bool:
    """Whether a parameter of ``template`` is declared with template arguments that name its own parameters."""
    text = preprocessor._template_function_parameter_text(template) or ""
    return any(
        name in set(IDENTIFIER_RE.findall(arguments))
        for arguments in re.findall(r"<([^;{}()]*)>", text)
        for name in template.template_parameters
        if name
    )


def constrained_call_carriers(
    preprocessor: Any,
    templates: Sequence[Any],
    constrained_names: Set[str],
    overloaded_names: Set[str],
    references: Iterable[Any],
    required_names: AbstractSet[str] = frozenset(),
) -> List[Any]:
    """The carrier templates among ``templates``, in source order.

    ``templates`` are the free function templates outside aggregates. ``overloaded_names`` are names that also
    declare a concrete free function. ``references`` are the call references of every candidate and constrained
    name, outside member calls. ``required_names`` name templates that are carriers by themselves.
    """
    overloads: dict = {}
    for template in templates:
        overloads.setdefault(template.name, []).append(template)
    unambiguous = {
        name
        for name, declared in overloads.items()
        if len(declared) == 1
        or (
            name in required_names
            and (
                _told_apart_by_argument_count(preprocessor, declared)
                or not any(template.template_constraints for template in declared)
            )
        )
    }
    candidates = [
        template
        for template in templates
        if not template.template_constraints
        and template.name in unambiguous
        and template.name not in constrained_names
        and (
            template.name not in overloaded_names
            or (
                template.name in required_names
                and all(
                    _takes_a_template_id(preprocessor, declared)
                    for declared in overloads[template.name]
                )
            )
        )
    ]
    positions_by_name: dict = {}
    for reference in references:
        positions_by_name.setdefault(reference.name, []).append(reference.span[0])

    carriers: List[Any] = [
        template for template in candidates if template.name in required_names
    ]
    needed = set(constrained_names) | {template.name for template in carriers}
    changed = True
    while changed:
        changed = False
        for template in candidates:
            if template in carriers:
                continue
            if any(
                template.body_start <= position < template.span[1]
                for name in needed
                for position in positions_by_name.get(name, ())
            ):
                carriers.append(template)
                needed.add(template.name)
                changed = True
    return sorted(carriers, key=lambda template: template.span)
