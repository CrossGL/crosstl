"""Default template arguments that only a forward declaration states.

::

    template <typename T, int step = 2> T blend(T a, int count);
    ...
    template <typename T, int step> T blend(T a, int count) { ... }

The default arguments of a template are those of all its declarations together ([temp.param]/12), and a definition must
not repeat one. Instantiation reads the definition, so ``merge_redeclared_defaults`` writes them there.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from .method_arity import with_every_parameter_named

__all__ = ["merge_redeclared_defaults"]

_STRUCT_RE = re.compile(r"\s*(?:struct|class)\s+([A-Za-z_]\w*)\s*(?=[:;{])")
_DECLARED_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*\Z")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class _Declaration(NamedTuple):
    """One declaration of a class or function template."""

    # What two declarations of one template have in common: the kind, the name and the types of the parameters.
    identity: tuple[str, ...]
    names: list[str | None]
    parameters: list[str]
    defaults: list[str | None]
    parameter_span: tuple[int, int]


def merge_redeclared_defaults(preprocessor: Any, code: str) -> str:
    """``code`` with the default template arguments of forward declarations in the definitions as well."""

    if "template" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    spans = preprocessor._find_template_declaration_spans(code)
    forward = [span for span in spans if "{" not in masked[span[0] : span[1]]]
    if not any("=" in masked[start:end] for start, end in forward):
        return code
    stated: dict[tuple[str, ...], _Declaration] = {}
    for span in forward:
        declaration = _template_declaration(preprocessor, code, masked, span)
        if declaration is not None and any(declaration.defaults):
            stated.setdefault(declaration.identity, declaration)
    if not stated:
        return code
    replacements = []
    for span in set(spans).difference(forward):
        definition = _template_declaration(preprocessor, code, masked, span)
        source = definition and stated.get(definition.identity)
        if not source:
            continue
        renamed = {
            old: new for old, new in zip(source.names, definition.names) if old and new
        }
        parameters = [
            (
                f"{parameter} = {preprocessor._replace_identifiers(default, renamed)}"
                if own is None and default is not None
                else parameter if own is None else f"{parameter} = {own}"
            )
            for parameter, own, default in zip(
                definition.parameters, definition.defaults, source.defaults
            )
        ]
        replacements.append((*definition.parameter_span, ", ".join(parameters)))
    return preprocessor._apply_text_replacements(code, replacements)


def _template_declaration(
    preprocessor: Any, code: str, masked: str, span: tuple[int, int]
) -> _Declaration | None:
    """The class or function template declared at ``span``, or None for another kind and a specialization."""

    start, end = span
    angle = masked.find("<", start)
    close = preprocessor._find_matching_template_param_angle(masked, angle)
    if close is None or close >= end:
        return None
    names = [
        parameter.name
        for parameter in preprocessor._parse_template_parameter_list(
            code[angle + 1 : close]
        )
    ]
    pairs = [
        preprocessor._split_top_level_assignment(parameter)
        for parameter in preprocessor._split_top_level_commas(code[angle + 1 : close])
    ]
    if not names or len(names) != len(pairs):
        return None
    stop = re.compile(r"[{;]").search(masked, close + 1, end)
    struct = _STRUCT_RE.match(masked, close + 1, end)
    if struct is not None:
        identity = ("struct", struct.group(1), str(len(names)))
    else:
        header = masked[close + 1 : stop.start() if stop is not None else end]
        types = preprocessor._function_parameter_list_span(header)
        name = types and _DECLARED_NAME_RE.search(header, 0, types[0])
        if not name or "operator" in header[: types[0]]:
            return None
        positions = {name: f"${index}" for index, name in enumerate(names) if name}
        declarations = [
            preprocessor._split_top_level_assignment(parameter)[0]
            for parameter in preprocessor._split_top_level_commas(
                header[types[0] + 1 : types[1]]
            )
            if parameter.strip()
        ]
        identity = (
            "function",
            name.group(1),
            str(len(names)),
            *(
                _unnamed_type(preprocessor, declaration, positions)
                for declaration in with_every_parameter_named(declarations)
            ),
        )
    return _Declaration(
        identity,
        names,
        [declaration.strip() for declaration, _default in pairs],
        [default and default.strip() for _declaration, default in pairs],
        (angle + 1, close),
    )


def _unnamed_type(
    preprocessor: Any, declaration: str, positions: dict[str, str]
) -> str:
    """The type of a parameter without its name, with the template's parameters by their ``positions``."""

    name = preprocessor._declared_data_member_name(declaration)
    if name:
        declaration = re.sub(
            rf"\b{re.escape(name)}\b(?!.*\b{re.escape(name)}\b)", "", declaration
        )
    words = _TOKEN_RE.findall(declaration)
    return " ".join(positions[word] if word in positions else word for word in words)
