"""Constrained function templates that no code outside unused templates names.

A Metal library header often declares a family of overloads selected by ``enable_if``::

    template <typename T, enable_if_t<is_metal_atomic<T>, bool> = true>
    T load(device holder<T>* object, size_t offset) { ... }

    template <typename T, enable_if_t<!is_metal_atomic<T>, bool> = true>
    T load(device holder<T>* object, size_t offset) { ... }

A function template that nothing names is never instantiated, so it contributes no code to the program
([temp.inst]/4). The constrained call pass binds every call of such a template in concrete code to the
instantiation that overload resolution selects, and removes the templates it consulted. The overloads that no
concrete code calls stay. A CrossGL generic function has no constraint, so the importer would turn the family into
several unconstrained generics with one signature, an ambiguous and unfaithful program, or refuse the source when a
body needs a choice that only the constraint decides, such as the partial specialization ``holder<T>`` names.

:func:`prune_unreferenced_constrained_templates` removes those overloads before the importer reads the source:

* The *live* names are the function names that code outside function templates and their explicit
  specializations spells, and, transitively, the names that templates and specializations of a live name spell.
  A name is matched textually, so any mention, a call, prototype, address or same-named member, keeps it live. Only
  ``::metal::sqrt`` and ``metal::precise::sqrt``, which name the Metal library, do not name ``c10::metal::sqrt``.
* Of the names that are not live, it removes those with a constrained template, and the names whose templates or
  specializations spell a removed name, since their generic bodies would call an overload whose contract the
  importer cannot express. Explicit specializations of a removed name go with it ([temp.expl.spec]/1).

A concrete function with the name of a constrained template, and a call of it, do not keep the template live. The call
pass gives each instantiation that it binds a name of its own, so a call that kept the name selects that function. Nor
does a call from outside the namespace of the template, which selects the library function of that name.

A template whose body calls through a qualifier that names one of its template parameters, as
``CTile::Frag_t::mma(...)``, is removed in the same way when nothing live names it: the call's owner is known only once
the template is instantiated ([temp.dep.type]), a CrossGL generic function has no such call, and the importer refuses
it (``static_member_calls.MetalDependentMemberCallRefusal``), which it need not do for a template the program never
instantiates. The same holds for a constant such as ``Op::init``.

So is a template that calls a ``precise`` library function: CrossGL keeps that contract by the operand's type, which a
generic function does not have (``precise::sqrt(x)`` with ``T x``), so the importer refuses the body.

So is a template with a local type that a trait of its parameters decides, as ``using acc = opmath_t<T>;``: which
specialization of the trait applies is known only for a concrete type.

So is a template that deduces a value from an integral constant (``deduced_tags.py``): a generic function would have
the default of the value in its place.

Templates of the last three kinds and those that only read such a constant stay in a library without an entry point.

A struct template that nothing live names is not instantiated either ([temp.inst]/2), so the names its member functions
spell are not live. It is removed only with a function template that its members would call.

A name can be live while one of its overloads is not: no call outside templates can select ``shift(Pair<T>, ushort)``
when the program instantiates no ``Pair``. Such an overload is removed when its body calls its own name, as
``shift(p.index, n)`` for another overload, because a generic function would read as a call of itself.

Other unconstrained templates that nothing names stay, as before, because CrossGL can express them as generics. Member
templates of concrete aggregates are not considered; their bodies count as code outside function templates.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Tuple

from .deduced_tags import tag_deducing_template_names
from .name_patterns import any_name

__all__ = [
    "names_library",
    "per_type_template_names",
    "prune_unreferenced_constrained_templates",
]

Span = Tuple[int, int]


def _free_templates(preprocessor: Any, code: str) -> list[Any]:
    templates = preprocessor._find_template_functions(code)
    if not templates:
        return []
    aggregate_spans = sorted(
        [struct.span for struct in preprocessor._find_concrete_struct_definitions(code)]
        + [struct.span for struct in preprocessor._find_template_structs(code)]
    )
    return [
        template
        for template in templates
        if preprocessor._containing_span(template.span[0], aggregate_spans) is None
    ]


# The qualifier of a name that lookup finds in the Metal library only. ``metal::sqrt`` in a namespace of the source that
# has its own ``metal`` can name that one. ``numeric_limits<T>::min`` is a member of the library's class.
_LIBRARY_QUALIFIER = re.compile(
    r"(?:(?<![\w>])::\s*metal\s*::\s*(?:(?:precise|fast)\s*::\s*)?"
    r"|(?<![\w:])(?:metal\s*::\s*)?(?:precise|fast)\s*::\s*"
    r"|\bnumeric_limits\s*<[^<>;]*>\s*::\s*)\Z"
)


def names_library(masked: str, position: int) -> bool:
    """Whether the name at ``position`` has a qualifier that lookup resolves in the Metal library only."""

    start = max(0, position - 64)
    return _LIBRARY_QUALIFIER.search(masked, start, position) is not None


def _referenced_names(
    masked: str,
    spans: Iterable[Span],
    pattern: re.Pattern,
    names: set[str],
    others: Iterable[int] = (),
) -> set[str]:
    found: set[str] = set()
    for start, end in spans:
        for match in pattern.finditer(masked, start, end):
            if (
                match.group(0) in names
                and match.start() not in others
                and not names_library(masked, match.start())
            ):
                found.add(match.group(0))
    return found


def _concrete_overload_mentions(
    preprocessor: Any, code: str, templates: list[Any]
) -> set[int]:
    """Where concrete code names a function that has the name of a constrained template.

    The constrained call pass has given the instantiations that reached functions call names of their own. A call that
    kept the name selects a concrete function of that name.
    """
    names = {template.name for template in templates if template.template_constraints}
    spans = sorted(tuple(template.span) for template in templates)
    overloads: dict[str, set[int]] = {}
    found: set[int] = set()
    functions = preprocessor._find_non_template_function_definitions(code, spans)
    for function in functions:
        if function.name not in names:
            continue
        header_end = function.body_span[0] - 1
        opening = re.compile(rf"(?<![\w$]){re.escape(function.name)}\s*\(").search(
            code, function.span[0], header_end
        )
        close = opening and preprocessor._find_matching_delimiter(
            code, opening.end() - 1, "(", ")"
        )
        if close:
            found.add(opening.start())
            overloads.setdefault(function.name, set()).add(
                _argument_count(preprocessor, code[opening.end() : close])
            )
    if not overloads:
        return found
    call = re.compile(rf"(?<![\w$.])(?P<name>{any_name(sorted(overloads))})\s*\(")
    reached = set(preprocessor._reachable_function_spans(code, spans) or ())
    for function in functions:
        if function.span not in reached:
            continue
        for match in call.finditer(code, *function.body_span):
            close = preprocessor._find_matching_delimiter(
                code, match.end() - 1, "(", ")"
            )
            count = close and _argument_count(preprocessor, code[match.end() : close])
            if count in overloads[match.group("name")]:
                found.add(match.start())
    return found


def _library_mentions(
    preprocessor: Any, code: str, masked: str, templates: list[Any]
) -> set[int]:
    """Where code outside templates calls a constrained template's name from a place that sees none of its templates.

    ``simd_max(x)`` under ``using namespace metal;`` is the library's, not ``c10::metal::simd_max``.
    """
    by_name: dict[str, list[Any]] = {}
    for template in templates:
        by_name.setdefault(template.name, []).append(template)
    names = [
        name
        for name, declared in sorted(by_name.items())
        if any(template.template_constraints for template in declared)
        and all(template.namespace for template in declared)
    ]
    if not names:
        return set()
    spans = sorted(tuple(template.span) for template in templates)
    visibility = preprocessor._metal_namespace_visibility(code)
    call = re.compile(rf"(?<![\w$.:])(?<!->)(?P<name>{any_name(names)})\s*\(")
    return {
        match.start()
        for match in call.finditer(masked)
        if preprocessor._containing_span(match.start(), spans) is None
        and not any(
            preprocessor._metal_template_function_call_visible(
                template, match.group("name"), match.start(), visibility, None
            )
            for template in by_name[match.group("name")]
        )
    }


def _argument_count(preprocessor: Any, text: str) -> int:
    return len(preprocessor._split_top_level_commas(text)) if text.strip() else 0


def _closure(seeds: set[str], edges: dict[str, set[str]]) -> set[str]:
    reached = set(seeds)
    pending = sorted(seeds)
    while pending:
        name = pending.pop()
        for target in sorted(edges.get(name, ())):
            if target not in reached:
                reached.add(target)
                pending.append(target)
    return reached


def _names_through_a_parameter(
    masked: str, template: Any, constants: bool = True
) -> bool:
    """Whether the body of ``template`` calls a member, or with ``constants`` reads one, through a qualifier that
    starts with a template parameter."""
    parameters = [
        name
        for name in getattr(template, "template_parameters", None) or ()
        if isinstance(name, str) and name
    ]
    body_start = getattr(template, "body_start", None)
    if not parameters or body_start is None:
        return False
    alternatives = "|".join(re.escape(name) for name in parameters)
    after = "[(,);]" if constants else r"\("
    call = re.compile(
        rf"(?<![\w$:.])(?<!\btypename )(?:{alternatives})(?:\s*<[^;{{}}()]*>)?"
        rf"(?:\s*::\s*(?:template\s+)?[A-Za-z_]\w*(?:\s*<[^;{{}}()]*>)?)+\s*{after}"
    )
    return call.search(masked, body_start, template.span[1]) is not None


_ENTRY_POINT = re.compile(r"\b(?:kernel|vertex|fragment)\b")
_PRECISE_CALL = re.compile(r"\bprecise\s*::\s*[A-Za-z_]\w*\s*\(")


def _calls_a_precise_function(masked: str, template: Any) -> bool:
    body_start = getattr(template, "body_start", None)
    return (
        body_start is not None
        and _PRECISE_CALL.search(masked, body_start, template.span[1]) is not None
    )


def per_type_template_names(
    preprocessor: Any, code: str, templates: Iterable[Any]
) -> set[str]:
    """Names of the templates that call a ``precise`` function or name a member of a parameter (``Pad::apply(x)``).

    Only an instantiation can express either."""
    masked = preprocessor._mask_comments_and_literals(code)
    return {
        template.name
        for template in templates
        if _calls_a_precise_function(masked, template)
        or _names_through_a_parameter(masked, template)
    }


_LOCAL_TRAIT_ALIAS = re.compile(
    r"\busing\s+[A-Za-z_]\w*\s*=\s*(?:typename\s+)?(?:::\s*)?(?!metal\s*::|vec\s*<|matrix\s*<|array\s*<)"
    r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*\s*<([^;{}]*);"
)


def _has_a_local_trait_type(masked: str, template: Any) -> bool:
    body_start = getattr(template, "body_start", None)
    if body_start is None:
        return False
    parameters = set(template.template_parameters)
    return any(
        parameters & set(re.findall(r"[A-Za-z_]\w*", match.group(1)))
        for match in _LOCAL_TRAIT_ALIAS.finditer(masked, body_start, template.span[1])
    )


def _never_selected_overloads(
    preprocessor: Any, code: str, masked: str, templates: list[Any]
) -> set[Span]:
    """Spans of the templates that call their own name and take a value of a class template without instantiations."""
    structs = preprocessor._find_template_structs(code)
    declarations = [tuple(item.span) for item in [*templates, *structs]]
    primaries = {struct.name for struct in structs}
    # `Pair<float> p;` outside templates is an instantiation too.
    primaries -= {
        match.group(1)
        for match in re.finditer(r"([A-Za-z_]\w*)\s*<", masked)
        if match.group(1) in primaries
        and not any(start <= match.start() < end for start, end in declarations)
    }
    instantiated = {
        str(primary).split("::")[-1]
        for primary, _ in preprocessor._materialized_struct_specializations.values()
    }
    primaries -= instantiated
    if not primaries:
        return set()
    dormant = re.compile(rf"(?<![\w:])(?:{any_name(sorted(primaries))})\s*<")
    found: dict[Span, str] = {}
    candidates = []
    for template in templates:
        parameters = preprocessor._template_function_parameter_text(template)
        if (
            template.body_start is not None
            and parameters
            and "&" not in parameters
            and "*" not in parameters
            and dormant.search(parameters)
        ):
            candidates.append(template)
            body = masked[template.body_start : template.span[1]]
            if re.search(rf"(?<![\w.]){re.escape(template.name)}\s*\(", body):
                found[tuple(template.span)] = template.name
    names = set(found.values())
    return set(found) | {
        tuple(template.span)
        for template in candidates
        if names
        and re.search(
            rf"(?<![\w.])(?:{any_name(sorted(names))})\s*\(",
            masked[template.body_start : template.span[1]],
        )
    }


def prune_unreferenced_constrained_templates(preprocessor: Any, code: str) -> str:
    """Return ``code`` without the constrained free function templates, and those that call through a dependent
    qualifier or call a ``precise`` function, that only unused code names."""

    templates = _free_templates(preprocessor, code)
    if any(
        str(template.namespace or "").split("::")[0] == "metal"
        for template in templates
    ):
        # The source adds to the library's own namespace, so a library qualifier can name one of its templates.
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    never_selected = _never_selected_overloads(preprocessor, code, masked, templates)
    if never_selected:
        code = preprocessor._apply_text_replacements(
            code, [(start, end, "") for start, end in sorted(never_selected)]
        )
        return prune_unreferenced_constrained_templates(preprocessor, code)
    constrained_names = {
        template.name for template in templates if template.template_constraints
    }
    # A library without an entry point is translated for its templates, not for what they instantiate.
    has_entry_point = _ENTRY_POINT.search(masked) is not None
    if has_entry_point:
        constrained_names |= tag_deducing_template_names(preprocessor, code, templates)
    constrained_names |= {
        template.name
        for template in templates
        if template.name not in constrained_names
        and (
            _names_through_a_parameter(masked, template, constants=has_entry_point)
            or (
                has_entry_point
                and (
                    _calls_a_precise_function(masked, template)
                    or _has_a_local_trait_type(masked, template)
                )
            )
        )
    }
    if not constrained_names:
        return code
    spans_by_name: dict[str, list[Span]] = {}
    for template in templates:
        spans_by_name.setdefault(template.name, []).append(tuple(template.span))
    specializations = preprocessor._find_explicit_template_function_specializations(
        code, include_namespaced=True
    )
    for specialization in specializations.values():
        spans_by_name.setdefault(str(specialization["name"]), []).append(
            tuple(specialization["span"])
        )
    for struct in preprocessor._find_template_structs(code):
        spans_by_name.setdefault(struct.name, []).append(tuple(struct.span))
    names = set(spans_by_name)
    all_spans = sorted({span for spans in spans_by_name.values() for span in spans})
    pattern = re.compile(r"(?<![\w$])[A-Za-z_]\w*")

    concrete = _concrete_overload_mentions(
        preprocessor, code, templates
    ) | _library_mentions(preprocessor, code, masked, templates)
    outside: set[str] = set()
    position = 0
    for start, end in [*all_spans, (len(masked), len(masked))]:
        if start > position:
            outside |= _referenced_names(
                masked, [(position, start)], pattern, names, concrete
            )
        position = max(position, end)

    edges = {
        name: _referenced_names(masked, spans, pattern, names) - {name}
        for name, spans in spans_by_name.items()
    }
    live = _closure(outside, edges)
    unused = names - live
    removed = constrained_names & unused
    changed = bool(removed)
    while changed:
        changed = False
        for name in sorted(unused - removed):
            if edges[name] & removed:
                removed.add(name)
                changed = True
    if not removed:
        return code
    # A declaration nested in another one goes with its enclosing declaration or stays with it.
    removals = sorted(
        {
            (start, end, "")
            for name in removed
            for start, end in spans_by_name[name]
            if not any(
                (outer_start, outer_end) != (start, end)
                and outer_start <= start
                and end <= outer_end
                for outer_start, outer_end in all_spans
            )
        }
    )
    return preprocessor._apply_text_replacements(code, removals)
