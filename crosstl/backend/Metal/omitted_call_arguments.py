"""Calls of function templates that leave out arguments with default values.

::

    template <typename T, int step = 2>
    T blend(T a, int count = step + 1) { ... }

    out[0] = blend(value);

A default argument deduces nothing ([temp.deduct.type]/5) and may name the template's parameters, which only the call
binds, so it cannot be written at the call. ``overload_defaulted_templates`` gives such a template an overload for each
number of arguments that a call in the file has::

    template <typename T, int step = 2>
    T blend(T a) { return blend<T, step>(a, step + 1); }

The template itself loses its default values, so that one function is left for each number of arguments. Files in which
every call writes all arguments, or all template arguments apart from defaulted flags, keep their text.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import Any, NamedTuple

from .method_arity import with_every_parameter_named

__all__ = ["overload_defaulted_templates"]

_DECLARED_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*\Z")
_VOID_RE = re.compile(r"\bvoid\b(?!\s*\*)")


class _DefaultedTemplate(NamedTuple):
    """A free function template whose last parameters have default values."""

    name: str
    template_parameters: list[Any]
    # The text up to the parameter list, the parameters and their default values.
    head: str
    declarations: list[str]
    defaults: list[str | None]
    parameter_span: tuple[int, int]
    end: int

    @property
    def required(self) -> int:
        """How many arguments every call writes."""
        return next(
            (i for i, value in enumerate(self.defaults) if value is not None),
            len(self.defaults),
        )

    @property
    def explicit_prefix(self) -> int:
        """How many explicit template arguments let a call keep its defaults."""
        # A trailing flag with a default needs no deduction unless it
        # occurs in a function parameter, as N in array<T, N> does.
        # Keep forwarding omitted types so the concrete overload can
        # substitute them into the default expressions.
        names = set(re.findall(r"[A-Za-z_]\w*", " ".join(self.declarations)))
        return max(
            (
                i
                for i, parameter in enumerate(self.template_parameters, 1)
                if parameter.is_type_parameter
                or parameter.default is None
                or parameter.name in names
            ),
            default=1,
        )


def overload_defaulted_templates(preprocessor: Any, code: str) -> str:
    """``code`` with an overload for each call of a function template that leaves out arguments to deduce it."""

    if "template" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    templates = [
        template
        for span in _free_template_spans(preprocessor, code, masked)
        if (template := _defaulted_template(preprocessor, code, masked, span))
    ]
    if not templates:
        return code
    counts, deduced = _call_argument_counts(preprocessor, code, masked, templates)
    replacements = []
    for template in templates:
        shorter = [
            count
            for count in sorted(counts[template.name], reverse=True)
            if template.required <= count < len(template.declarations)
        ]
        if not deduced[template.name].intersection(shorter):
            continue
        replacements.append(
            (*template.parameter_span, ", ".join(template.declarations))
        )
        overloads = "\n".join(
            _overload(preprocessor, template, count) for count in shorter
        )
        replacements.append((template.end, template.end, f"\n{overloads}\n"))
    return preprocessor._apply_text_replacements(code, replacements)


def _free_template_spans(
    preprocessor: Any, code: str, masked: str
) -> list[tuple[int, int]]:
    """The template declarations of ``code`` at file or namespace scope."""

    spans = preprocessor._find_template_declaration_spans(code)
    if not any("=" in masked[start:end] for start, end in spans):
        return []
    positions, depths = [0], [0]
    for match in re.finditer(r"[{}]", masked):
        positions.append(match.end())
        depths.append(depths[-1] + (1 if match.group() == "{" else -1))
    namespaces = preprocessor._find_namespace_spans(code)
    return [
        (start, end)
        for start, end in spans
        if depths[bisect_right(positions, start) - 1]
        == sum(1 for namespace in namespaces if namespace[0] <= start < namespace[1])
    ]


def _defaulted_template(
    preprocessor: Any, code: str, masked: str, span: tuple[int, int]
) -> _DefaultedTemplate | None:
    """The function template declared at ``span`` if parameters of it have default values that calls can leave out."""

    start, end = span
    angle = masked.find("<", start)
    close = preprocessor._find_matching_template_param_angle(masked, angle)
    if close is None or close >= end:
        return None
    stop = re.compile(r"[{;]").search(masked, close + 1, end)
    header_end = stop.start() if stop is not None else end
    header = masked[close + 1 : header_end]
    parameter_start = preprocessor._function_parameter_start(header)
    name = parameter_start and _DECLARED_NAME_RE.search(header, 0, parameter_start)
    if not name or "operator" in header[:parameter_start]:
        return None
    parameter_start += close + 1
    parameter_end = preprocessor._find_matching_delimiter(
        code, parameter_start, "(", ")"
    )
    if (
        parameter_end is None
        or parameter_end > header_end
        and "{" not in masked[parameter_start:parameter_end]
        or "..." in masked[start:parameter_end]
        or "&&" in masked[parameter_start:parameter_end]
    ):
        return None
    pairs = [
        preprocessor._split_top_level_assignment(parameter)
        for parameter in preprocessor._split_top_level_commas(
            code[parameter_start + 1 : parameter_end]
        )
        if parameter.strip()
    ]
    if all(default is None for _declaration, default in pairs):
        return None
    if "->" in masked[parameter_end : _body_start(masked, parameter_end, end)]:
        # A result type after the parameters may name one that the overload lacks.
        return None
    parameters = preprocessor._parse_template_parameter_list(code[angle + 1 : close])
    unnamed = [parameter.name is None for parameter in parameters]
    if unnamed != sorted(unnamed):
        return None
    return _DefaultedTemplate(
        name.group(1),
        parameters,
        code[start:parameter_start],
        with_every_parameter_named([declaration.strip() for declaration, _ in pairs]),
        [default if default is None else default.strip() for _, default in pairs],
        (parameter_start + 1, parameter_end),
        end,
    )


def _body_start(masked: str, position: int, end: int) -> int:
    found = re.compile(r"[{;]").search(masked, position, end)
    return found.start() if found is not None else end


def _call_argument_counts(
    preprocessor: Any, code: str, masked: str, templates: list[_DefaultedTemplate]
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """The numbers of arguments in the calls of each name, and in those that deduce template arguments."""

    longest: dict[str, int] = {}
    for template in templates:
        longest[template.name] = max(
            longest.get(template.name, 0), template.explicit_prefix
        )
    counts: dict[str, set[int]] = {name: set() for name in longest}
    deduced: dict[str, set[int]] = {name: set() for name in longest}
    headers = {template.parameter_span[0] - 1 for template in templates}
    pattern = re.compile(rf"(?<![\w.])(?<!->)(?:{'|'.join(map(re.escape, longest))})\b")
    for match in pattern.finditer(masked):
        position = re.compile(r"\s*").match(masked, match.end()).end()
        written = 0
        if masked[position : position + 1] == "<":
            close = preprocessor._find_matching_angle(code, position)
            if close is None:
                continue
            written = len(
                preprocessor._split_top_level_commas(code[position + 1 : close])
            )
            position = re.compile(r"\s*").match(masked, close + 1).end()
        if masked[position : position + 1] != "(" or position in headers:
            continue
        close = preprocessor._find_matching_delimiter(code, position, "(", ")")
        if close is None:
            continue
        count = sum(
            1
            for argument in preprocessor._split_top_level_commas(
                code[position + 1 : close]
            )
            if argument.strip()
        )
        counts[match.group()].add(count)
        if written < longest[match.group()]:
            deduced[match.group()].add(count)
    return counts, deduced


def _overload(preprocessor: Any, template: _DefaultedTemplate, count: int) -> str:
    """The overload of ``template`` that takes ``count`` arguments."""

    kept = template.declarations[:count]
    arguments = (
        preprocessor._parameter_identifier_names(", ".join(kept)) if kept else []
    )
    for declaration, default in zip(
        template.declarations[count:], template.defaults[count:]
    ):
        if default.startswith("{"):
            default = (
                f"{preprocessor._function_parameter_value_type(declaration)}{default}"
            )
        arguments.append(default)
    bound = ", ".join(
        parameter.name
        for parameter in template.template_parameters
        if parameter.name is not None
    )
    call = f"{template.name}{f'<{bound}>' if bound else ''}({', '.join(arguments)})"
    head = template.head[: template.head.rfind(template.name)]
    result = "" if _VOID_RE.search(head[head.rfind(">") + 1 :]) else "return "
    return f"{template.head}({', '.join(kept)}) {{ {result}{call}; }}"
