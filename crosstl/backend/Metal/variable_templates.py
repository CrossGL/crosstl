"""Materialize Metal value variable templates at their concrete uses.

``template <typename T> constexpr constant uint packing_size = sizeof(uint) / sizeof(T);`` is
read as ``packing_size<uchar>`` once the enclosing template is concrete. CrossGL has no variable
templates, so each concrete use becomes the definition's initializer with the template arguments
substituted: a folded literal of the declared type when the initializer is an integral constant
expression, and otherwise the initializer converted to the declared type. The declared type can name the
template's parameters (``constexpr constant T two = T(2)``), and a specialization
(``template <> constexpr constant int two<int> = 5``) gives the value for the arguments that it matches.

A boolean variable template (``is_complex_v<T>``) also selects constrained overloads, and its definition stays for
that; ``fold_boolean_variable_templates`` writes ``true`` or ``false`` for its uses in concrete code. A name with
more than one primary definition, or arguments that several specializations match equally well, are left untouched for
the existing fail-closed paths, as is every use that still sits inside an unmaterialized template.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from crosstl.translator.refusals import TranslationRefusal

from .constraint_variables import ConstraintVariables, variable_template_condition
from .name_patterns import any_name
from .preprocessing.support import _MetalTemplateStruct

_DEFINITION = re.compile(
    r"\s*(?:(?:static|inline)\s+)*constexpr\s+(?:(?:static|inline|constant|const)\s+)*"
    r"(?P<type>(?:unsigned\s+(?:int|long|short|char)|unsigned|(?:metal\s*::\s*)?vec\s*<[^<>;=]*>|[A-Za-z_]\w*))\s*"
    r"(?<!\w)(?P<name>[A-Za-z_]\w*)\s*(?P<partial><)?"
)

# Declared type -> literal suffix for a folded integral value.
_LITERAL_SUFFIX = {
    "uint": "u",
    "unsigned": "u",
    "unsigned int": "u",
    "uint32_t": "u",
    "int": "",
    "int32_t": "",
}
_INTEGRAL_TYPES = {
    "char",
    "uchar",
    "short",
    "ushort",
    "long",
    "ulong",
    "size_t",
    "ptrdiff_t",
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int64_t",
    "uint64_t",
    "unsigned char",
    "unsigned short",
    "unsigned long",
}
_SPELLING = {
    "unsigned": "uint",
    "unsigned int": "uint",
    "unsigned char": "uchar",
    "unsigned short": "ushort",
    "unsigned long": "ulong",
}
_ONE_TOKEN_TYPE = re.compile(r"[A-Za-z_]\w*|(?:metal::)?vec<[\w, ]+>")
# How many values can stand inside each other, `fact<5>` through `fact<4>` and so on.
_NESTED_VALUES = 64


class MetalValueVariableTemplateError(TranslationRefusal):
    """A value variable template whose declared type has no functional-cast spelling."""

    code = "project.translate.metal-variable-template-unsupported"


def _cast_spelling(value_type: str) -> str:
    """Return the one-token spelling that a functional cast to ``value_type`` needs.

    Every multi-word type the declaration pattern admits has a one-token Metal alias; any other
    declared type is a single identifier and is already a valid cast spelling.
    """
    alias = _SPELLING.get(value_type)
    if alias is not None:
        return alias
    if _ONE_TOKEN_TYPE.fullmatch(value_type) is None:
        raise MetalValueVariableTemplateError(
            f"value variable template type '{value_type}' has no one-token cast spelling"
        )
    return value_type


@dataclass(frozen=True)
class ValueVariableTemplate:
    name: str
    value_type: str
    parameters: Tuple[str, ...]
    expression: str
    span: Tuple[int, int]
    # The arguments that a specialization is written for, None for the primary template.
    patterns: Optional[Tuple[str, ...]] = None
    defaults: Dict[str, str] = field(default_factory=dict)
    # The parameters that are values, such as ``int N``, with their types.
    value_types: Dict[str, str] = field(default_factory=dict)

    @property
    def template(self) -> _MetalTemplateStruct:
        """This template as the choice among specializations of structure templates reads one."""
        return _MetalTemplateStruct(
            name=self.name,
            template_parameters=list(self.parameters),
            span=self.span,
            source="",
            template_parameter_defaults=self.defaults,
            template_parameter_types=self.value_types,
        )


def find_value_variable_templates(
    preprocessor, code: str
) -> Dict[str, List[ValueVariableTemplate]]:
    """The value variable templates that have one primary definition, which comes first, with their specializations."""
    ignored = preprocessor._find_comment_and_literal_spans(code)
    definitions: Dict[str, List[ValueVariableTemplate]] = {}
    unread = set()
    for match in re.finditer(r"\btemplate\s*<", code):
        start = match.start()
        if preprocessor._containing_span(start, ignored) is not None:
            continue
        angle_start = code.find("<", start)
        angle_end = preprocessor._find_matching_template_param_angle(code, angle_start)
        if angle_end is None:
            continue
        header = _DEFINITION.match(code, angle_end + 1)
        if header is None:
            continue
        value_type = " ".join(header.group("type").split())
        name = header.group("name")
        if value_type in {"bool", "struct", "class", "union", "enum", "auto"}:
            continue
        equals = header.end()
        patterns = None
        if header.group("partial"):
            pattern_end = preprocessor._find_matching_angle(code, equals - 1)
            if pattern_end is None:
                unread.add(name)
                continue
            patterns = tuple(
                preprocessor._split_top_level_commas(code[equals:pattern_end])
            )
            equals = pattern_end + 1
        while equals < len(code) and code[equals].isspace():
            equals += 1
        semicolon = code.find(";", equals)
        if semicolon == -1 or code[equals] != "=":
            if patterns is not None:
                unread.add(name)
            continue
        expression = code[equals + 1 : semicolon].strip()
        records = preprocessor._parse_template_parameter_list(
            code[angle_start + 1 : angle_end]
        )
        parameters = tuple(record.name for record in records if record.name)
        if (
            not expression
            or not (parameters or patterns)
            or any(record.is_variadic for record in records)
        ):
            unread.add(name)
            continue
        definitions.setdefault(name, []).append(
            ValueVariableTemplate(
                name=name,
                value_type=value_type,
                parameters=parameters,
                expression=expression,
                span=(start, semicolon + 1),
                patterns=patterns,
                defaults={
                    record.name: record.default
                    for record in records
                    if record.name and record.default is not None
                },
                value_types={
                    record.name: record.declared_type
                    for record in records
                    if record.name
                    and not record.is_type_parameter
                    and record.declared_type is not None
                },
            )
        )
    found = {}
    for name, candidates in definitions.items():
        primaries = [
            candidate for candidate in candidates if candidate.patterns is None
        ]
        if len(primaries) == 1 and name not in unread:
            found[name] = primaries + [
                candidate for candidate in candidates if candidate.patterns is not None
            ]
    return found


def _chosen_definition(
    preprocessor,
    candidates: List[ValueVariableTemplate],
    arguments: List[str],
    code: str,
    position: int,
):
    """The definition that ``name<arguments>`` means with the values of its parameters, or None.

    An explicit specialization comes first, then the most specialized partial one, then the primary template
    ([temp.spec.partial.match]).
    """
    primary, *specializations = candidates
    completed = preprocessor._template_arguments_with_resolved_defaults(
        primary.template, arguments
    )
    if completed is None:
        return None
    wanted = preprocessor._struct_specialization_comparison_key(primary.name, completed)
    partial = []
    for candidate in specializations:
        if candidate.parameters:
            partial.append(candidate)
        elif (
            preprocessor._struct_specialization_comparison_key(
                primary.name, list(candidate.patterns)
            )
            == wanted
        ):
            return candidate, {}
    matches = []
    for candidate in partial:
        bindings = preprocessor._partial_struct_specialization_bindings(
            candidate.template,
            list(candidate.patterns),
            completed,
            code=code,
            position=position,
        )
        if bindings is not None:
            matches.append((candidate, bindings))
    if not matches:
        return primary, dict(zip(primary.parameters, completed))
    best = preprocessor._most_specialized_struct_partials(
        primary.name,
        completed,
        [(candidate.template, bindings) for candidate, bindings in matches],
        [list(candidate.patterns) for candidate, _bindings in matches],
        code=code,
        position=position,
    )[0]
    return next(
        (candidate, bindings)
        for candidate, bindings in matches
        if candidate.span == best[0].span
    )


def _is_construction_of(preprocessor, expression: str, value_type: str) -> bool:
    """Whether ``expression`` is ``value_type(...)`` or ``value_type{...}`` and nothing else."""
    rest = expression[len(value_type) :].lstrip()
    if not expression.startswith(value_type) or rest[:1] not in ("(", "{"):
        return False
    closer = ")" if rest[0] == "(" else "}"
    end = preprocessor._find_matching_delimiter(rest, 0, rest[0], closer)
    return end == len(rest) - 1


def _render_value(
    preprocessor,
    definition: ValueVariableTemplate,
    bindings: Dict[str, str],
    array_bound=False,
    before_instantiation=False,
) -> Optional[str]:
    """The value as an expression.

    ``before_instantiation``, None for a number that is not known yet and that names no member: the size of a
    structure is known once every structure template has its instances.
    """
    expression = preprocessor._replace_identifiers(definition.expression, bindings)
    declared_type = preprocessor._normalize_template_argument_text(
        preprocessor._replace_identifiers(definition.value_type, bindings)
    )
    value_type = _cast_spelling(declared_type)
    if expression.startswith("{"):
        return f"{value_type}{expression}"
    integral = declared_type in _LITERAL_SUFFIX or declared_type in _INTEGRAL_TYPES
    if integral:
        ok, value = preprocessor._evaluate_static_integral_expression(expression)
        if ok and isinstance(value, int) and not isinstance(value, bool):
            if array_bound and value > 0:
                # An array bound converts to the size type; only its value matters.
                return str(value)
            suffix = _LITERAL_SUFFIX.get(declared_type)
            if suffix is not None and (suffix == "" or value >= 0):
                literal = f"{value}{suffix}"
                return f"({literal})" if value < 0 else literal
            return f"{value_type}({value})"
        if before_instantiation and "::" not in expression and "<" not in expression:
            return None
    if _is_construction_of(preprocessor, expression, value_type):
        return expression
    return f"{value_type}({expression})"


def fold_boolean_variable_templates(preprocessor, code: str) -> str:
    """``code`` with each concrete use of its boolean variable templates replaced by the value it has there.

    A use whose arguments no trait is known for stays, and is refused where it is needed.
    """
    variables = ConstraintVariables(code)
    names = {
        name
        for name, definitions in variables.at(preprocessor)[0].items()
        if not any(definition.member for definition in definitions)
    }
    if not names:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    template_spans = preprocessor._find_template_declaration_spans(code)
    pattern = re.compile(
        r"(?<![\w.:])(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*(?:"
        + any_name(sorted(names))
        + r")\s*(?=<)"
    )
    replacements = []
    for match in pattern.finditer(code):
        start = match.start()
        if (
            preprocessor._containing_span(start, ignored) is not None
            or preprocessor._containing_span(start, template_spans) is not None
        ):
            continue
        angle_end = preprocessor._find_matching_angle(code, match.end())
        if angle_end is None:
            continue
        value = variable_template_condition(
            preprocessor, variables, code[start : angle_end + 1], start
        )
        if value is not None:
            replacements.append((start, angle_end + 1, "true" if value else "false"))
    return preprocessor._apply_text_replacements(code, replacements)


def expand_value_variable_templates(preprocessor, text: str) -> str:
    """The text of a template instance with the values of the program's variable templates.

    ``rank<T>`` with ``Rank<T>::value`` as its value needs an instance of ``Rank``, and ``if constexpr (rank<T> > 1)``
    needs the number, so neither can wait until every template has its instances.
    """
    templates = preprocessor._variable_templates
    if not templates or "<" not in text:
        return text
    use = _uses_of(tuple(sorted(templates)))
    for _ in range(_NESTED_VALUES):
        if use.search(text) is None:
            break
        expanded = _materialize_values_once(
            preprocessor, text, templates, before_instantiation=True
        )
        if expanded == text:
            break
        text = expanded
    return text


def materialize_value_variable_templates(preprocessor, code: str) -> str:
    """``code`` with each concrete use of its value variable templates replaced by the value it has there."""
    # A value can name the next one, as `fact<N - 1>` in `fact<N>` does.
    for _ in range(_NESTED_VALUES):
        templates = find_value_variable_templates(preprocessor, code)
        if not templates:
            break
        materialized = _materialize_values_once(preprocessor, code, templates)
        if materialized == code:
            break
        code = materialized
    return code


@lru_cache(maxsize=64)
def _uses_of(names: Tuple[str, ...]) -> "re.Pattern[str]":
    return re.compile(
        r"(?<![\w.])(?:(?:[A-Za-z_]\w*)?\s*::\s*)*\b(?P<name>"
        + any_name(names)
        + r")\s*<"
    )


def _materialize_values_once(
    preprocessor,
    code: str,
    templates: Dict[str, List[ValueVariableTemplate]],
    before_instantiation: bool = False,
) -> str:
    ignored = preprocessor._find_comment_and_literal_spans(code)
    template_spans = preprocessor._find_template_declaration_spans(code)
    replacements = []
    for match in _uses_of(tuple(sorted(templates))).finditer(code):
        start = match.start()
        if preprocessor._containing_span(start, ignored) is not None:
            continue
        if preprocessor._containing_span(start, template_spans) is not None:
            continue
        angle_start = match.end() - 1
        angle_end = preprocessor._find_matching_angle(code, angle_start)
        if angle_end is None:
            continue
        arguments = [
            preprocessor._normalize_template_argument_text(argument)
            for argument in preprocessor._split_top_level_commas(
                code[angle_start + 1 : angle_end]
            )
            if argument.strip()
        ]
        chosen = _chosen_definition(
            preprocessor, templates[match.group("name")], arguments, code, start
        )
        if chosen is None:
            continue
        before = code[:start].rstrip()
        after = code[angle_end + 1 :].lstrip()
        array_bound = before.endswith("[") and after.startswith("]")
        value = _render_value(preprocessor, *chosen, array_bound, before_instantiation)
        if value is not None:
            replacements.append((start, angle_end + 1, value))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
