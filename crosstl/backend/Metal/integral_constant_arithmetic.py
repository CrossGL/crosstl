"""Fold arithmetic between integral-constant values in materialized Metal bodies.

A Metal library may define ``integral_constant<T, v>`` together with free operator templates such as::

    template <typename T, T tv, typename U, U uv>
    constexpr auto operator*(integral_constant<T, tv>, integral_constant<U, uv>) {
      constexpr auto res = tv * uv;
      return integral_constant<decltype(res), res>{};
    }

When both operands of ``a * b`` are integral constants, overload resolution selects that template, because it is an
exact match while the built-in candidate needs a user-defined conversion on each operand ([over.match.oper],
[over.ics.rank]). The expression therefore has the type ``integral_constant<int, a * b>`` and no run-time value. The
preprocessor verifies the struct and operator shapes once per source (``_configure_integral_constant_contracts``).
This module rewrites such expressions in the bodies of materialized functions, after template parameters were
substituted, into a value-initialized construction of the result type, so later passes materialize that type and the
code generators never see an operator applied to two aggregates.

Operands are function parameters whose declared type is an integral constant and that the body does not redeclare,
integral-constant constructions such as ``Int<4>{}``, and the results of earlier folds. A candidate ``A op B`` is
folded only when it is a complete subexpression under C++ precedence and associativity, so ``x + a * b`` folds
``a * b`` and ``a * b * x`` folds ``a * b``, while ``x * a * b`` and ``-a * b`` stay unchanged. Every operand is
free of side effects, so replacing the operator call by its constant result preserves the program's behaviour.
A construction that a materialized function leaves beside another operand is written as its number.
"""

from __future__ import annotations

import re
import weakref
from typing import TYPE_CHECKING, Callable

from .integral_constant_locals import (
    integral_constant_local_atoms,
    resolve_static_member_template_arguments,
)
from .name_patterns import any_name

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .preprocessor import MetalPreprocessor

_PRECEDENCE = {
    "*": 13,
    "/": 13,
    "%": 13,
    "+": 12,
    "-": 12,
    "<<": 11,
    ">>": 11,
    "<": 10,
    "<=": 10,
    ">": 10,
    ">=": 10,
    "==": 9,
    "!=": 9,
    "&": 8,
    "^": 7,
    "|": 6,
    "&&": 5,
    "||": 4,
}
# Operator spellings, longest first, so ``<<=`` is never read as ``<<``.
_OPERATOR_TOKENS = (
    "<<=",
    ">>=",
    "&&",
    "||",
    "<<",
    ">>",
    "<=",
    ">=",
    "==",
    "!=",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    "++",
    "--",
    "->",
    "::",
    "+",
    "-",
    "*",
    "/",
    "%",
    "<",
    ">",
    "&",
    "^",
    "|",
    "!",
    "~",
    "=",
    "?",
    ":",
)
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})
_BOUNDARY_CHARACTERS = "([{,;}?:"
# Keywords that precede an expression, so an operator after them is unary.
_OPERAND_KEYWORDS = {"return", "case", "else", "do", "throw", "co_return", "co_yield"}
_CONSTRUCTION = re.compile(
    r"(?P<type>(?:[A-Za-z_]\w*\s*::\s*)*(?:Int|integral_constant)\s*<[^<>;{}]*>)"
    r"\s*\{\s*\}"
)
_QUALIFIER = re.compile(r"^(?P<qualifier>(?:[A-Za-z_]\w*\s*::\s*)*)")
# Any spelling of the verified templates, so locals declared as ``Int<1> mm{};`` are found.
_TEMPLATE_ID = re.compile(r"\b(?:Int|integral_constant)\s*<")
_MAX_FOLDS = 256
# Per preprocessor: the materialized struct names an index was built from, and the pattern matching a value
# construction ``integral_constant_int_4{}`` of the ones that are integral constants.
_MATERIALIZED_PATTERNS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def materialized_construction_pattern(
    preprocessor: MetalPreprocessor,
) -> re.Pattern | None:
    """Pattern of ``Name{}`` for every materialized struct that is an integral-constant specialization."""
    specializations = preprocessor._materialized_struct_specializations
    key = tuple(specializations)
    cached = _MATERIALIZED_PATTERNS.get(preprocessor)
    if cached is not None and cached[0] == key:
        return cached[1]
    names = sorted(
        name
        for name, (source_name, _arguments) in specializations.items()
        if source_name.rsplit("::", 1)[-1] == "integral_constant"
        and _integral_constant_parts(preprocessor, name) is not None
    )
    pattern = (
        re.compile(rf"(?<![\w:.])(?P<type>{any_name(names)})" r"\s*\{\s*\}")
        if names
        else None
    )
    _MATERIALIZED_PATTERNS[preprocessor] = (key, pattern)
    return pattern


def fold_integral_constant_parameter_arithmetic(
    preprocessor: MetalPreprocessor,
    parameters: str,
    body: str,
    static_members: Callable[[], Callable] | None = None,
) -> str:
    """Return ``body`` with integral-constant arithmetic between its operands folded.

    ``static_members`` returns a substituter for ``Owner::member`` constants (``static_member_constant_substituter``);
    with it, template arguments such as ``Int<Frag::kRows>`` are first replaced by their values.
    """
    operators = preprocessor._integral_constant_binary_operators
    if not operators or not preprocessor._integral_constant_contract_verified:
        return body
    if static_members is not None:
        body = resolve_static_member_template_arguments(
            preprocessor,
            body,
            static_members,
            lambda type_text: _integral_constant_parts(preprocessor, type_text),
        )
    parameter_types = _integral_constant_parameter_types(preprocessor, parameters, body)
    materialized = materialized_construction_pattern(preprocessor)
    if (
        not parameter_types
        and _TEMPLATE_ID.search(body) is None
        and (materialized is None or materialized.search(body) is None)
    ):
        return body
    parameter_names = {
        name
        for name in (
            preprocessor._declared_data_member_name(parameter)
            for parameter in preprocessor._split_top_level_commas(parameters)
        )
        if name
    }
    for _ in range(_MAX_FOLDS):
        folded = _fold_once(
            preprocessor,
            body,
            parameter_types,
            operators,
            parameter_names,
            materialized,
        )
        if folded is None:
            break
        body = folded
    return body


def integral_constants_as_numbers(preprocessor: MetalPreprocessor, body: str) -> str:
    """``body`` with the number for each construction that is left as an operand of a built-in operator.

    ``x + Int<0>{}`` converts the constant to its value type, because no other operand is an integral constant. Call
    this after the folds, on the body of a materialized function.
    """
    if (
        not preprocessor._integral_constant_binary_operators
        or not preprocessor._integral_constant_contract_verified
    ):
        return body
    materialized = materialized_construction_pattern(preprocessor)
    masked = preprocessor._mask_comments_and_literals(body)
    replacements = []
    for pattern in filter(None, (_CONSTRUCTION, materialized)):
        for match in pattern.finditer(masked):
            before = _operator_ending_at(masked, len(masked[: match.start()].rstrip()))
            after = _operator_at(masked, _skip_space(masked, match.end()))
            if after not in _ARITHMETIC and not (
                before is not None
                and before[0] in _ARITHMETIC
                and _ends_operand(masked, before[1])
            ):
                continue
            parts = _integral_constant_parts(preprocessor, match.group("type"))
            if parts is None:
                continue
            base, value = parts
            number = preprocessor._static_integral_literal_text(value)
            if base != "int":
                number = f"{base}({number})"
            elif value < 0:
                number = f"({number})"
            replacements.append((match.start(), match.end(), number))
    if not replacements:
        return body
    return preprocessor._apply_text_replacements(body, sorted(set(replacements)))


def fold_integral_constant_function_arithmetic(
    preprocessor: MetalPreprocessor,
    function_text: str,
    static_members: Callable[[], Callable] | None = None,
) -> str:
    """Fold integral-constant arithmetic inside one function definition."""
    if not preprocessor._integral_constant_binary_operators:
        return function_text
    open_paren = preprocessor._function_parameter_start(function_text)
    if open_paren is None:
        return function_text
    close_paren = preprocessor._find_matching_delimiter(
        function_text, open_paren, "(", ")"
    )
    if close_paren is None:
        return function_text
    body_open = preprocessor._find_next_top_level_char(
        function_text, close_paren + 1, "{"
    )
    if body_open is None or body_open < 0:
        return function_text
    body_close = preprocessor._find_matching_delimiter(
        function_text, body_open, "{", "}"
    )
    if body_close is None:
        return function_text
    body = function_text[body_open + 1 : body_close]
    folded = fold_integral_constant_parameter_arithmetic(
        preprocessor,
        function_text[open_paren + 1 : close_paren],
        body,
        static_members,
    )
    if folded == body:
        return function_text
    parameters = function_text[open_paren + 1 : close_paren]
    preserved = preprocessor._preserve_parameter_usage(parameters, body, folded)
    return (
        function_text[: open_paren + 1]
        + preserved
        + function_text[close_paren : body_open + 1]
        + folded
        + function_text[body_close:]
    )


def _integral_constant_parameter_types(
    preprocessor: MetalPreprocessor, parameters: str, body: str
) -> dict[str, str]:
    shadowed = preprocessor._local_variable_names(body)
    types: dict[str, str] = {}
    for parameter in preprocessor._split_top_level_commas(parameters):
        name = preprocessor._declared_data_member_name(parameter)
        if not name or name in shadowed:
            continue
        if preprocessor._lambda_binds_identifier(body, name):
            continue
        parameter_type = preprocessor._function_parameter_value_type(parameter)
        if _integral_constant_parts(preprocessor, parameter_type) is None:
            continue
        types[name] = parameter_type
    return types


def _integral_constant_parts(
    preprocessor: MetalPreprocessor, type_text: str
) -> tuple[str, int] | None:
    unqualified = _QUALIFIER.sub("", type_text.strip(), count=1)
    parts = preprocessor._integral_constant_type_parts(unqualified)
    if parts is not None:
        return parts
    specialization = preprocessor._materialized_struct_specializations.get(
        preprocessor._normalize_inferred_type(type_text)
    )
    if specialization is None:
        return None
    source_name, source_arguments = specialization
    return preprocessor._integral_constant_type_parts(
        f"{source_name.rsplit('::', 1)[-1]}<{', '.join(source_arguments)}>"
    )


def _fold_once(
    preprocessor: MetalPreprocessor,
    body: str,
    parameter_types: dict[str, str],
    operators,
    parameter_names: set[str] = frozenset(),
    materialized: re.Pattern | None = None,
) -> str | None:
    masked = preprocessor._mask_comments_and_literals(body)
    ungrouped = _strip_grouping_parentheses(preprocessor, body, masked)
    if ungrouped is not None:
        return ungrouped
    atoms = _atoms(preprocessor, masked, parameter_types)
    if materialized is not None:
        atoms.extend(
            (match.start(), match.end(), match.group("type"))
            for match in materialized.finditer(masked)
            if not _is_member_or_scope_operand(masked, match.start())
        )
    atoms.extend(
        integral_constant_local_atoms(
            preprocessor,
            masked,
            set(parameter_names),
            lambda type_text: _integral_constant_parts(preprocessor, type_text),
        )
    )
    atoms.sort()
    for left, right in zip(atoms, atoms[1:]):
        operator_start = _skip_space(masked, left[1])
        operator = _operator_at(masked, operator_start)
        if operator not in operators or operator not in _PRECEDENCE:
            continue
        if _skip_space(masked, operator_start + len(operator)) != right[0]:
            continue
        if not _left_context_allows(masked, left[0], operator):
            continue
        if not _right_context_allows(masked, right[1], operator):
            continue
        result_type = preprocessor._integral_constant_binary_result_type(
            _QUALIFIER.sub("", _canonical_type(preprocessor, left[2]), count=1),
            _QUALIFIER.sub("", _canonical_type(preprocessor, right[2]), count=1),
            operator,
        )
        if result_type is None:
            continue
        replacement = _result_spelling(preprocessor, left[2], result_type)
        if replacement is None:
            continue
        return body[: left[0]] + replacement + "{}" + body[right[1] :]
    return None


def _strip_grouping_parentheses(
    preprocessor: MetalPreprocessor, body: str, masked: str
) -> str | None:
    """Drop ``( C )`` around one integral-constant construction ``C``.

    Parentheses around a primary expression do not change its value or type ([expr.prim.paren]). Parentheses that
    follow an identifier, ``)`` or ``]`` belong to a call or a cast and are kept.
    """
    for match in re.finditer(r"\(\s*", masked):
        construction = _CONSTRUCTION.match(masked, match.end())
        if construction is None:
            continue
        if _integral_constant_parts(preprocessor, construction.group("type")) is None:
            continue
        close = _skip_space(masked, construction.end())
        if close >= len(masked) or masked[close] != ")":
            continue
        previous = match.start() - 1
        while previous >= 0 and masked[previous].isspace():
            previous -= 1
        if previous >= 0 and masked[previous] in ")]>":
            continue
        if previous >= 0 and (masked[previous].isalnum() or masked[previous] == "_"):
            word = re.search(r"\w+$", masked[: previous + 1]).group(0)
            if word not in _OPERAND_KEYWORDS:
                continue
        return (
            body[: match.start()]
            + body[construction.start() : construction.end()]
            + body[close + 1 :]
        )
    return None


def _atoms(
    preprocessor: MetalPreprocessor, masked: str, parameter_types: dict[str, str]
) -> list[tuple[int, int, str]]:
    atoms: list[tuple[int, int, str]] = []
    for match in _CONSTRUCTION.finditer(masked):
        if _is_member_or_scope_operand(masked, match.start()):
            continue
        if _integral_constant_parts(preprocessor, match.group("type")) is None:
            continue
        atoms.append((match.start(), match.end(), match.group("type")))
    if parameter_types:
        names = any_name(sorted(parameter_types))
        for match in re.finditer(rf"(?<![\w.])(?:{names})\b", masked):
            if _is_member_or_scope_operand(masked, match.start()):
                continue
            atoms.append((match.start(), match.end(), parameter_types[match.group(0)]))
    atoms.sort()
    return atoms


def _canonical_type(preprocessor: MetalPreprocessor, type_text: str) -> str:
    specialization = preprocessor._materialized_struct_specializations.get(
        preprocessor._normalize_inferred_type(type_text)
    )
    if specialization is None:
        return type_text
    source_name, source_arguments = specialization
    return f"{source_name.rsplit('::', 1)[-1]}<{', '.join(source_arguments)}>"


def _result_spelling(
    preprocessor: MetalPreprocessor, operand_type: str, result_type: str
) -> str | None:
    """Spell the folded type the way the left operand's type is spelled."""
    if preprocessor._normalize_inferred_type(
        operand_type
    ) in preprocessor._materialized_struct_specializations and not re.search(
        r"<", operand_type
    ):
        source_name, arguments = _split_template_id(preprocessor, result_type)
        for name, (
            source,
            source_arguments,
        ) in preprocessor._materialized_struct_specializations.items():
            if (
                source.rsplit("::", 1)[-1] == source_name
                and [
                    preprocessor._normalize_template_argument_text(argument)
                    for argument in source_arguments
                ]
                == arguments
            ):
                return name
        # No struct is materialized for the result yet; later passes materialize the template spelling.
        return result_type
    qualifier = _QUALIFIER.match(operand_type.strip()).group("qualifier")
    unqualified = operand_type.strip()[len(qualifier) :]
    _base, value = preprocessor._integral_constant_type_parts(result_type)
    literal = preprocessor._static_integral_literal_text(value)
    if re.match(r"Int\s*<", unqualified):
        return f"{qualifier}Int<{literal}>"
    return f"{qualifier}integral_constant<int, {literal}>"


def _split_template_id(
    preprocessor: MetalPreprocessor, type_text: str
) -> tuple[str, list[str]]:
    name, _, arguments = type_text.partition("<")
    return name.strip(), [
        preprocessor._normalize_template_argument_text(argument)
        for argument in preprocessor._split_top_level_commas(arguments[:-1])
    ]


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _operator_at(text: str, index: int) -> str | None:
    for token in _OPERATOR_TOKENS:
        if text.startswith(token, index):
            return token
    return None


def _operator_ending_at(text: str, end: int) -> tuple[str, int] | None:
    for token in _OPERATOR_TOKENS:
        start = end - len(token)
        if start >= 0 and text[start:end] == token:
            return token, start
    return None


def _ends_operand(text: str, index: int) -> bool:
    previous = index - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    if previous < 0:
        return False
    if text[previous].isalnum() or text[previous] == "_":
        word = re.search(r"\w+$", text[: previous + 1]).group(0)
        return word not in _OPERAND_KEYWORDS
    return text[previous] in ")]}"


def _is_member_or_scope_operand(text: str, start: int) -> bool:
    previous = start - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    return text[max(0, previous - 1) : previous + 1] in ("->", "::") or (
        previous >= 0 and text[previous] == "."
    )


def _left_context_allows(text: str, start: int, operator: str) -> bool:
    previous = start - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    if previous < 0 or text[previous] in _BOUNDARY_CHARACTERS:
        return previous < 0 or text[previous] != ":" or text[previous - 1] != ":"
    if text[previous].isalnum() or text[previous] == "_":
        word = re.search(r"[A-Za-z_]\w*$", text[: previous + 1])
        return word is not None and word.group(0) == "return"
    found = _operator_ending_at(text, previous + 1)
    if found is None:
        return False
    token, token_start = found
    if token not in _PRECEDENCE:
        # Assignment, conditional and comma bind more loosely than any folded
        # operator; increments, member access and unary operators bind tighter.
        return token in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=")
    if not _ends_operand(text, token_start):
        return False
    return _PRECEDENCE[token] < _PRECEDENCE[operator]


def _right_context_allows(text: str, end: int, operator: str) -> bool:
    following = _skip_space(text, end)
    if following >= len(text) or text[following] in ")],;}?:":
        return following >= len(text) or not text.startswith("::", following)
    token = _operator_at(text, following)
    if token is None or token not in _PRECEDENCE:
        return False
    return _PRECEDENCE[token] <= _PRECEDENCE[operator]
