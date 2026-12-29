"""Materialize Metal value variable templates at their concrete uses.

``template <typename T> constexpr constant uint packing_size = sizeof(uint) / sizeof(T);`` is
read as ``packing_size<uchar>`` once the enclosing template is concrete. CrossGL has no variable
templates, so each concrete use becomes the definition's initializer with the template arguments
substituted: a folded literal of the declared type when the initializer is an integral constant
expression, and otherwise the initializer converted to the declared type. An array, a vector, a structure or a value
that names something of its namespace becomes a constant of its own, ``weights_float`` for ``weights<float>``.

The declared type may be a template parameter (``constexpr constant T two = T(2);``), and the arguments select a
partial or explicit specialization ([temp.spec.partial.match]).

A boolean variable template (``is_complex_v<T>``) also selects constrained overloads, and its definition stays for
that; ``fold_boolean_variable_templates`` writes ``true`` or ``false`` for its uses in concrete code. A name with more
than one primary definition is left untouched for the existing fail-closed paths, as is every use that still sits
inside an unmaterialized template.
"""

import re
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Mapping, Optional, Tuple

from crosstl.translator.refusals import TranslationRefusal

from .constraint_variables import ConstraintVariables, variable_template_condition
from .function_specialization import unique_specialization_identifier
from .name_patterns import any_name
from .partial_struct_specializations import (
    MATCH,
    UNDECIDED,
    select_partial_specialization,
)

_QUALIFIERS = re.compile(r"\s*(?:(?:static|inline|constexpr|constant|const)\b\s*)+")
_NAME_AT_END = re.compile(r"(?P<name>[A-Za-z_]\w*)\s*$")
_EXTENTS_AT_END = re.compile(r"(?:\[[^][]*\]\s*)+$")
_NOT_VALUE_TYPES = frozenset({"auto", "bool", "class", "enum", "struct", "union"})
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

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
_ONE_TOKEN_TYPE = re.compile(r"[A-Za-z_]\w*")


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
    """A primary definition, or a specialization with the argument patterns it is written for."""

    name: str
    qualifiers: str
    value_type: str
    extents: str
    parameters: Tuple[str, ...]
    type_parameters: frozenset
    defaults: Mapping[str, str]
    expression: str
    span: Tuple[int, int]
    namespace: str
    patterns: Optional[Tuple[str, ...]] = None


@dataclass
class ValueVariableTemplates:
    """The value variable templates that have one primary definition, with their specializations."""

    primaries: Dict[str, ValueVariableTemplate]
    specializations: Dict[str, List[tuple]]

    @classmethod
    def of(cls, preprocessor, code: str) -> "ValueVariableTemplates":
        """The ones that ``code`` declares."""
        definitions: Dict[str, List[ValueVariableTemplate]] = {}
        if re.search(r"\btemplate\s*<", code):
            for definition in _value_variable_definitions(preprocessor, code):
                definitions.setdefault(definition.name, []).append(definition)
        found = cls({}, {})
        for name, candidates in definitions.items():
            primaries = [entry for entry in candidates if entry.patterns is None]
            if len(primaries) != 1:
                continue
            found.primaries[name] = primaries[0]
            found.specializations[name] = [
                (entry, entry.patterns, entry.parameters)
                for entry in candidates
                if entry.patterns is not None
            ]
        return found

    @cached_property
    def _uses(self):
        return (
            re.compile(
                r"(?<![\w.])(?P<scope>(?:(?:[A-Za-z_]\w*)?\s*::\s*)*)\b(?P<name>"
                + any_name(sorted(self.primaries))
                + r")\s*<"
            )
            if self.primaries
            else None
        )

    def uses(self, preprocessor, code: str):
        """``(match, end, arguments)`` of each use in the concrete text of ``code``."""
        if self._uses is None or self._uses.search(code) is None:
            return
        ignored = preprocessor._find_comment_and_literal_spans(code)
        template_spans = preprocessor._find_template_declaration_spans(code)
        for match in self._uses.finditer(code):
            start = match.start()
            if (
                preprocessor._containing_span(start, ignored) is not None
                or preprocessor._containing_span(start, template_spans) is not None
            ):
                continue
            angle_end = preprocessor._find_matching_angle(code, match.end() - 1)
            if angle_end is None:
                continue
            arguments = [
                preprocessor._normalize_template_argument_text(argument)
                for argument in preprocessor._split_top_level_commas(
                    code[match.end() : angle_end]
                )
            ]
            arguments = self._completed(preprocessor, match["name"], arguments)
            if arguments is not None:
                yield match, angle_end + 1, arguments

    def _completed(self, preprocessor, name, arguments):
        """``arguments`` followed by the defaults of the parameters without one, or ``None``."""
        primary = self.primaries[name]
        arguments = [argument for argument in arguments if argument]
        for parameter in primary.parameters[len(arguments) :]:
            default = primary.defaults.get(parameter)
            if default is None:
                return None
            arguments.append(
                preprocessor._normalize_template_argument_text(
                    preprocessor._replace_identifiers(
                        default, dict(zip(primary.parameters, arguments))
                    )
                )
            )
        return arguments if len(arguments) == len(primary.parameters) else None

    def select(self, name, arguments):
        """The definition that ``name<arguments>`` uses and the values of its parameters."""
        status, chosen, bindings, reason = select_partial_specialization(
            self.specializations[name], arguments
        )
        if status == UNDECIDED:
            raise MetalValueVariableTemplateError(
                f"cannot tell which definition '{name}<{', '.join(arguments)}>' uses: {reason}"
            )
        if status != MATCH:
            chosen = self.primaries[name]
            bindings = dict(zip(chosen.parameters, arguments))
        return chosen, {
            parameter: (
                value
                if parameter in chosen.type_parameters
                or re.fullmatch(r"[\w:.]+|\(.*\)", value)
                else f"({value})"
            )
            for parameter, value in bindings.items()
        }


def _value_variable_definitions(preprocessor, code: str):
    ignored = preprocessor._find_comment_and_literal_spans(code)
    namespaces = None
    for match in re.finditer(r"\btemplate\s*<", code):
        start = match.start()
        if preprocessor._containing_span(start, ignored) is not None:
            continue
        angle_start = match.end() - 1
        angle_end = preprocessor._find_matching_template_param_angle(code, angle_start)
        if angle_end is None:
            continue
        qualifiers = _QUALIFIERS.match(code, angle_end + 1)
        if qualifiers is None or not {"constexpr", "constant", "const"} & set(
            qualifiers.group().split()
        ):
            continue
        end = _declarator_end(preprocessor, code, qualifiers.end())
        if end is None or code[end] not in "={":
            continue
        declared = _declared_variable(preprocessor, code[qualifiers.end() : end])
        semicolon = code.find(";", end)
        if declared is None or semicolon == -1:
            continue
        value_type, name, patterns, extents = declared
        expression = code[end + (code[end] == "=") : semicolon].strip()
        if not expression or (value_type in _NOT_VALUE_TYPES and not extents):
            continue
        records = preprocessor._parse_template_parameter_list(
            code[angle_start + 1 : angle_end]
        )
        if any(record.name is None or record.is_variadic for record in records) or (
            not records and patterns is None
        ):
            continue
        if namespaces is None:
            namespaces = preprocessor._find_namespace_spans(code)
        yield ValueVariableTemplate(
            name=name,
            qualifiers=" ".join(qualifiers.group().split()),
            value_type=value_type,
            extents=extents,
            parameters=tuple(record.name for record in records),
            type_parameters=frozenset(
                record.name for record in records if record.is_type_parameter
            ),
            defaults={
                record.name: record.default
                for record in records
                if record.default is not None
            },
            expression=expression,
            span=(start, semicolon + 1),
            namespace=preprocessor._namespace_at(namespaces, start),
            patterns=patterns,
        )


def _declarator_end(preprocessor, code: str, position: int) -> Optional[int]:
    """The ``=``, ``{``, ``(`` or ``;`` behind the declarator at ``position``."""
    while position < len(code):
        character = code[position]
        if character in "={(;}":
            return position
        if character == "<":
            closing = preprocessor._find_matching_angle(code, position)
            if closing is None:
                return None
            position = closing
        position += 1
    return None


def _declared_variable(preprocessor, text: str):
    """``(type, name, argument patterns, array extents)`` of a declarator with its type."""
    text = text.rstrip()
    extents = _EXTENTS_AT_END.search(text)
    if extents is not None:
        text, extents = text[: extents.start()].rstrip(), extents.group().strip()
    patterns = None
    if text.endswith(">"):
        opening = next(
            (
                match.start()
                for match in re.finditer("<", text)
                if preprocessor._find_matching_angle(text, match.start())
                == len(text) - 1
            ),
            None,
        )
        if opening is None:
            return None
        patterns = tuple(
            preprocessor._normalize_template_argument_text(pattern)
            for pattern in preprocessor._split_top_level_commas(text[opening + 1 : -1])
        )
        text = text[:opening]
    name = _NAME_AT_END.search(text)
    if name is None:
        return None
    value_type = " ".join(text[: name.start()].split())
    if patterns is not None and value_type.endswith("::"):
        value_type = re.sub(r"\s*(?:[A-Za-z_]\w*\s*::\s*)+$", "", value_type)
    if not value_type or value_type.split()[0] in {"using", "typename", "class"}:
        return None
    return value_type, name["name"], patterns, extents or ""


def _integral_value(preprocessor, value_type: str, expression: str) -> Optional[int]:
    """The value of an integral constant expression of a variable of ``value_type``."""
    if value_type not in _LITERAL_SUFFIX and value_type not in _INTEGRAL_TYPES:
        return None
    ok, value = preprocessor._evaluate_static_integral_expression(expression)
    if ok and isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _render_value(value_type: str, expression: str, value, array_bound=False):
    if value is not None:
        if array_bound and value > 0:
            # An array bound converts to the size type; only its value matters.
            return str(value)
        suffix = _LITERAL_SUFFIX.get(value_type)
        if suffix is not None and (suffix == "" or value >= 0):
            literal = f"{value}{suffix}"
            return f"({literal})" if value < 0 else literal
        return f"{_cast_spelling(value_type)}({value})"
    return f"{_cast_spelling(value_type)}({expression})"


def _value_of(preprocessor, definition, bindings):
    """The type and the initializer of ``definition`` for ``bindings``, a braced scalar as its one value."""
    value_type = preprocessor._replace_identifiers(definition.value_type, bindings)
    expression = preprocessor._replace_identifiers(definition.expression, bindings)
    if not definition.extents and value_type in preprocessor._METAL_SCALAR_TYPE_SIZES:
        braced = re.fullmatch(r"\{\s*([^{}]*?)\s*,?\s*\}", expression, re.DOTALL)
        if braced is not None:
            expression = braced[1] or "0"
    return value_type, expression


def _is_array_bound(code: str, start: int, end: int) -> bool:
    return code[:start].rstrip().endswith("[") and code[end:].lstrip().startswith("]")


def fold_integral_variable_templates(preprocessor, templates, code: str) -> str:
    """``code`` with the integral variable templates it uses as their values.

    An instantiated template names other ones by such a value, as in ``Width<half_of<8>>``, and they are told apart by
    their arguments. An argument that only the whole source declares could select another definition, so a use with
    one stays for ``materialize_value_variable_templates``.
    """
    replacements = []
    for match, end, arguments in templates.uses(preprocessor, code):
        name = match["name"]
        if templates.specializations[name] and not all(
            word in preprocessor._METAL_SCALAR_VECTOR_TYPES
            or word in preprocessor._METAL_SCALAR_TYPE_SIZES
            or word in {"metal", "vec"}
            for argument in arguments
            for word in _IDENTIFIER.findall(argument)
        ):
            continue
        definition, bindings = templates.select(name, arguments)
        if definition.extents:
            continue
        value_type, expression = _value_of(preprocessor, definition, bindings)
        value = _integral_value(preprocessor, value_type, expression)
        if value is not None:
            bound = _is_array_bound(code, match.start(), end)
            replacements.append(
                (
                    match.start(),
                    end,
                    _render_value(value_type, expression, value, bound),
                )
            )
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)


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


def materialize_value_variable_templates(preprocessor, code: str) -> str:
    """``code`` with the value of each concrete use, or the name of a constant that has it."""
    templates = ValueVariableTemplates.of(preprocessor, code)
    constants: Dict[Tuple[str, Tuple[str, ...]], str] = {}
    # A value may name other variable templates: `constexpr constant T tau = T(2) * pi<T>;`.
    while templates.primaries:
        materialized = _with_values(preprocessor, templates, code, constants)
        if materialized == code:
            break
        code = materialized
        templates = ValueVariableTemplates.of(preprocessor, code)
    return code


def _with_values(preprocessor, templates, code, constants):
    replacements = []
    declarations: Dict[int, List[str]] = {}
    aliases = None
    for match, end, arguments in templates.uses(preprocessor, code):
        start, name = match.start(), match["name"]
        if templates.specializations[name]:
            if aliases is None:
                aliases = preprocessor._collect_local_type_alias_bindings(
                    code, [(0, len(code))]
                )
            arguments = [
                preprocessor._canonicalize_type_aliases_at(argument, aliases, start)
                or argument
                for argument in arguments
            ]
        definition, bindings = templates.select(name, arguments)
        value_type, expression = _value_of(preprocessor, definition, bindings)
        value = (
            None
            if definition.extents
            else _integral_value(preprocessor, value_type, expression)
        )
        if value is not None or _is_written_in_place(
            preprocessor, definition, value_type, expression
        ):
            bound = _is_array_bound(code, start, end)
            text = _render_value(value_type, expression, value, bound)
        else:
            key = (name, tuple(arguments))
            if key not in constants:
                constants[key] = unique_specialization_identifier(
                    preprocessor._template_specialization_identifier(name, arguments),
                    set(_IDENTIFIER.findall(code)),
                    constants.values(),
                )
                extents = preprocessor._replace_identifiers(
                    definition.extents, bindings
                )
                declarations.setdefault(definition.span[1], []).append(
                    f"\n{definition.qualifiers} {value_type} {constants[key]}{extents} = {expression};"
                )
            text = re.sub(r"\s", "", match["scope"]) + constants[key]
        replacements.append((start, end, text))
    replacements += [
        (position, position, "".join(texts)) for position, texts in declarations.items()
    ]
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, sorted(replacements))


def _is_written_in_place(preprocessor, definition, value_type, expression) -> bool:
    """Whether ``value_type(expression)`` at the use means what the definition says."""
    if (
        definition.extents
        or expression.startswith("{")
        or value_type not in preprocessor._METAL_SCALAR_TYPE_SIZES
        and value_type not in _SPELLING
    ):
        return False
    if not definition.namespace:
        return True
    known = {*preprocessor._METAL_SCALAR_VECTOR_TYPES, "metal", "sizeof"}
    known.update(preprocessor._METAL_SCALAR_TYPE_SIZES)
    return all(word in known for word in _IDENTIFIER.findall(expression))
