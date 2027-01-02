"""Template arguments of a class that its initializer gives: ``Pair p(1.0f, x);`` is ``Pair<float> p(1.0f, x);``.

Metal 4 is C++17, where a declaration and an expression may name a class template without its arguments
([temp.class.deduct]). They come from the parameters of its constructors, or of its deduction guides
(``template <typename T> Pair(T, T) -> Pair<T>;``), as they do in a call of a function template. The passes that
instantiate templates look for the arguments in the text, so :func:`write_deduced_class_arguments` writes them there, in
the functions that are not templates, where the type of every argument is known.

Of several constructors and guides, the one that converts the fewest arguments decides. A class for which two give
different arguments keeps its spelling, for the importer's typed refusal.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, NamedTuple

from .call_template_deduction import (
    TemplateDeductionConflict,
    _normalized_type,
    deduce_omitted_template_arguments,
)
from .deduced_types import Unit
from .name_patterns import any_name

__all__ = ["write_deduced_class_arguments"]

_BEFORE = re.compile(
    r"(?:\b(?:struct|class|union|enum|typename|template)|::|->|\.|~)\Z"
)
_PARAMETER_NAME = re.compile(r"(?<=[\w>&*\s])\s*\b[A-Za-z_]\w*\s*\Z")
_DECLARED = re.compile(r"\s*(?P<name>[A-Za-z_]\w*)\s*(?P<opening>[({=])")
_VALUE = re.compile(r"\s*(?P<opening>[({])")
_CLOSING = {"(": ")", "{": "}"}


class _Candidate(NamedTuple):
    """A constructor or a deduction guide: its template parameters, the types it takes and the class it gives.

    ``order`` is its place where two of them take the arguments equally well: a guide that is not a template comes
    before one that is, and every guide before the constructors ([over.match.best]).
    """

    parameters: tuple[str, ...]
    types: tuple[str, ...]
    required: int
    result: tuple[str, ...]
    order: int


def _parameter_type(text: str) -> str:
    words = text.split("=", 1)[0].strip()
    named = _PARAMETER_NAME.sub("", words)
    # `T` alone is a type without a name.
    return (named if re.search(r"\w", named) else words).strip()


def _value_type(text: str) -> str:
    """The type that a parameter or an argument of the type ``text`` holds, without references."""
    return _normalized_type(text).replace("&", "").strip()


def _signature(preprocessor: Any, text: str) -> tuple[tuple[str, ...], int]:
    """The types of the parameters in ``text`` and how many of them have no default value."""
    declared = [
        part.strip()
        for part in preprocessor._split_top_level_commas(text)
        if part.strip() and part.strip() != "void"
    ]
    return tuple(map(_parameter_type, declared)), sum("=" not in p for p in declared)


def _constructors(preprocessor: Any, template: Any) -> Iterator[_Candidate]:
    source = preprocessor._mask_comments_and_literals(template.source)
    opening = source.find("{")
    names = tuple(template.template_parameters)
    for match in re.finditer(rf"(?<![\w~:.]){template.name}\s*\(", source):
        depth = source.count("{", 0, match.start()) - source.count(
            "}", 0, match.start()
        )
        close = preprocessor._find_matching_delimiter(source, match.end() - 1, "(", ")")
        if match.start() < opening or depth != 1 or close is None:
            continue
        before = source[: match.start()].rstrip()
        extra = ()
        if before.endswith(">"):
            header = re.search(r"\btemplate\s*<([^<>]*)>\Z", before)
            if header is None:
                continue
            extra = tuple(re.findall(r"(\w+)\s*(?:=[^,]*)?(?:,|\Z)", header[1]))
        types, required = _signature(preprocessor, source[match.end() : close])
        yield _Candidate((*names, *extra), types, required, names, 2)


def _guides(preprocessor: Any, masked: str, name: str) -> Iterator[_Candidate]:
    pattern = rf"(?:\btemplate\s*<(?P<head>[^<>]*)>\s*)?(?<![\w~:.]){name}\s*\((?P<types>[^;{{}}]*)\)\s*->\s*(?P<result>\w+)\s*(?=[<;])"
    for match in re.finditer(pattern, masked):
        if match["result"] == name:
            close = preprocessor._find_matching_angle(masked, match.end())
            if close is None:
                continue
            given = preprocessor._split_top_level_commas(
                masked[match.end() + 1 : close]
            )
        else:
            # An earlier round has instantiated the class that the guide names.
            origin = preprocessor._materialized_struct_specializations.get(
                match["result"]
            )
            if origin is None or origin[0] != name:
                continue
            given = origin[1]
        types, required = _signature(preprocessor, match["types"])
        yield _Candidate(
            tuple(re.findall(r"(\w+)\s*(?:=[^,]*)?(?:,|\Z)", match["head"] or "")),
            types,
            required,
            tuple(value.strip() for value in given),
            0 if match["head"] is None else 1,
        )


def _arguments(preprocessor: Any, template: Any, candidate: _Candidate, types: list):
    """The template arguments that ``candidate`` gives for arguments of the ``types``, or ``None``.

    With them comes the rank of the candidate: how many arguments it converts, then its order.
    """
    if not candidate.required <= len(types) <= len(candidate.types):
        return None
    try:
        found = deduce_omitted_template_arguments(
            [("typename", name) for name in candidate.parameters],
            0,
            candidate.types[: len(types)],
            types,
        )
    except TemplateDeductionConflict:
        return None
    defaults = template.template_parameter_defaults
    result = []
    for name, value in zip(template.template_parameters, candidate.result):
        written = preprocessor._replace_identifiers(value, found)
        if value in candidate.parameters and value not in found:
            if name not in defaults:
                return None
            written = preprocessor._replace_identifiers(defaults[name], found)
        result.append(written)
    converted = sum(
        _value_type(preprocessor._replace_identifiers(declared, found))
        != _value_type(given)
        for declared, given in zip(candidate.types, types)
    )
    return (converted, candidate.order), tuple(result)


def _deduced(unit: Unit, template: Any, candidates: list, value: str, position: int):
    """``Pair<float>`` or the structure that stands for it, for the initializer ``value`` of a ``Pair``."""
    preprocessor = unit.preprocessor
    given = [
        part.strip()
        for part in preprocessor._split_top_level_commas(value)
        if part.strip()
    ]
    types = [unit.type_of(part, position) for part in given]
    if len(given) == 1 and types[0]:
        # A copy has the type of the object it copies.
        origin = preprocessor._materialized_struct_specializations.get(types[0])
        if origin is not None and origin[0] == template.name:
            return types[0]
        if re.match(rf"{template.name}\s*<", types[0]):
            return types[0]
    if None in types:
        return None
    ranked: dict[tuple[int, int], set] = {}
    for candidate in candidates:
        taken = _arguments(preprocessor, template, candidate, types)
        if taken is not None:
            ranked.setdefault(taken[0], set()).add(taken[1])
    found = ranked[min(ranked)] if ranked else ()
    return f"{template.name}<{', '.join(found.pop())}>" if len(found) == 1 else None


def _edits(unit: Unit, templates: dict) -> Iterator[tuple[int, int, str]]:
    preprocessor, masked = unit.preprocessor, unit.masked
    candidates: dict[str, list] = {}
    sites = []
    for start, body, end in unit.functions():
        for match in unit.pattern.finditer(masked, body, end):
            name = match.group(1)
            following = _VALUE.match(masked, match.end())
            if following is None:
                following = _DECLARED.match(masked, match.end())
            if following is None or following.end() > end:
                continue
            # Only the previous token can qualify the class name. Skip even a
            # long masked comment, then look back at most one keyword. A regex
            # search with a start position still sees the preceding word boundary.
            previous = match.start()
            while previous and masked[previous - 1].isspace():
                previous -= 1
            if _BEFORE.search(masked, max(0, previous - len("typename")), previous):
                continue
            opening = following.end() - 1
            if masked[opening] == "=":
                close = masked.find(";", opening)
            else:
                close = preprocessor._find_matching_delimiter(
                    masked, opening, masked[opening], _CLOSING[masked[opening]]
                )
            if close is None or close < 0:
                continue
            if name not in candidates:
                candidates[name] = [
                    *_constructors(preprocessor, templates[name]),
                    *_guides(preprocessor, masked, name),
                ]
            value = unit.code[opening + 1 : close]
            whole = re.match(rf"\s*{name}\s*([({{])", value)
            if masked[opening] == "=" and whole:
                # `Pair p = Pair(1, 2);`
                inner = opening + 1 + whole.end() - 1
                last = preprocessor._find_matching_delimiter(
                    masked, inner, whole[1], _CLOSING[whole[1]]
                )
                if last is not None and not masked[last + 1 : close].strip():
                    value = unit.code[inner + 1 : last]
            elif masked[opening] == "=" and value.strip().startswith("{"):
                value = value.strip()[1:-1]
            sites.append((match, value))
            unit.read.add((start, end))
    for match, value in sites:
        name = match.group(1)
        found = _deduced(unit, templates[name], candidates[name], value, match.start())
        if found is not None:
            yield match.start(), match.end(), found


def write_deduced_class_arguments(preprocessor: Any, code: str) -> str:
    """``code`` with the template arguments of each class whose initializer gives them."""
    templates: dict[str, Any] = {}
    for template in preprocessor._find_template_structs(code):
        if (
            not template.is_forward_declaration
            and not template.variadic_template_parameters
            and preprocessor._template_struct_specialization_arguments(template) is None
        ):
            templates[template.name] = template
    if not templates or not re.search(
        rf"\b(?:{any_name(sorted(templates))})\s*(?:[A-Za-z_]\w*\s*)?[({{=]", code
    ):
        return code
    pattern = re.compile(rf"(?<![\w.])({any_name(sorted(templates))})\b(?!\s*(?:<|::))")
    edits = list(_edits(Unit(preprocessor, code, pattern), templates))
    return preprocessor._apply_text_replacements(code, edits) if edits else code
