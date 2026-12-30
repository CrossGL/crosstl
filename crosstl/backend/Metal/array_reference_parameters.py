"""Function templates that take an array by reference and deduce its length.

::

    template <typename T, int N>
    T total(thread const T (&x)[N]) { T s = 0; for (int i = 0; i < N; ++i) s += x[i]; return s; }

A call ``total(a)`` names no template argument: ``T`` and ``N`` come from the declaration ``float a[4]``
([temp.deduct.call]). CrossGL's generic functions have type parameters only, so the constrained call pass instantiates
such a template at the arguments of each reached call, as it does for the templates of
:mod:`.value_argument_callers`. The type of an argument that the pass infers has decayed to a pointer, so
:func:`array_arguments` reads the lengths from the declaration of the array that a call passes.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, NamedTuple, Sequence

from .array_element_receivers import array_extents_at
from .struct_instance_parameters import template_parameter_list

__all__ = [
    "array_arguments",
    "array_reference_template_names",
    "deduced_extents",
    "element_types",
]

_REFERENCE = re.compile(
    r"(?P<element>.+?)\(\s*&\s*(?:[A-Za-z_]\w*)?\s*\)\s*(?P<extents>\[.+\])", re.DOTALL
)
_NAME = re.compile(r"[A-Za-z_]\w*")
_MEMBER = re.compile(
    r"(?P<object>.+?)\s*(?:\.|->)\s*(?P<member>[A-Za-z_]\w*)", re.DOTALL
)
_SUBSCRIPT = re.compile(r"(?P<array>.+?)\s*\[[^\[\]]*\]", re.DOTALL)
_QUALIFIERS = re.compile(r"[*&]|\b(?:const|thread|device|constant|threadgroup)\b")
_LIST_START = re.compile(r"(.*?[\w>])\s+[A-Za-z_]\w*\s*(?:\[|=|,)", re.DOTALL)
_EXTENTS = re.compile(r"(?:\s*\[[^\[\]]*\])+\s*$")
_LAST_WORD = re.compile(r"(?:([A-Za-z_]\w*)|>)\s*$")
# Words that stand before the use of an array where a declaration has its type.
_STATEMENT_WORDS = frozenset({"return", "else", "do", "case", "goto", "typename"})


class ArrayArgument(NamedTuple):
    """An array that a call passes: its lengths, outermost first, and its elements' type if its declaration was found."""

    extents: list[str]
    element: str | None = None


def array_reference_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` with a parameter that deduces an extent of a referenced array."""
    if not templates or not re.search(r"\(\s*&", code):
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    names: set[str] = set()
    for template in templates:
        header = masked[template.span[1] - len(template.source) : template.body_start]
        for parameter in preprocessor._split_top_level_commas(
            template_parameter_list(preprocessor, header, template.name) or ""
        ):
            match = _REFERENCE.match(parameter.strip())
            if match and not set(template.template_parameters).isdisjoint(
                _NAME.findall(match["extents"])
            ):
                names.add(template.name)
                break
    return names


def array_arguments(
    preprocessor: Any, code: str, call: Any, views: tuple[Any, Any, Any, Mapping]
) -> list[ArrayArgument | None]:
    """The arrays that ``call`` passes, and ``None`` for any other argument.

    ``views`` are the types of the names that the call can see, as ``_infer_argument_type`` takes them; the last one
    holds the structures.
    """
    masked = preprocessor._mask_comments_and_literals(code)
    position = call.argument_open

    def array(expression):
        expression = expression.strip()
        while expression.startswith("(") and expression.endswith(")"):
            expression = expression[1:-1].strip()
        if _NAME.fullmatch(expression):
            return _declared_array(preprocessor, masked, expression, position)
        subscript = _SUBSCRIPT.fullmatch(expression)
        if subscript is not None:
            whole = array(subscript["array"])
            if whole is None or len(whole.extents) < 2:
                return None
            return whole._replace(extents=whole.extents[1:])
        member = _MEMBER.fullmatch(expression)
        if member is None:
            return None
        owner = preprocessor._infer_argument_type(member["object"], *views) or ""
        struct = views[-1].get(_QUALIFIERS.sub(" ", owner).strip())
        for field in getattr(struct, "data_members", None) or []:
            if field.name == member["member"]:
                extents = array_extents_at(field.array_suffix, 0)
                return ArrayArgument(extents) if extents else None
        return None

    return [
        found
        and found._replace(
            extents=_counted(preprocessor, code, call.span[0], found.extents)
        )
        for found in map(array, call.arguments)
    ]


def _counted(preprocessor, code, position, extents):
    """The numbers that ``extents`` stand for at ``position``, and the text of one that has no known value."""
    if any(map(_NAME.search, extents)):
        owners = [
            function.body_span
            for function in preprocessor._find_non_template_function_definitions(
                code, preprocessor._find_template_declaration_spans(code)
            )
            if function.body_span[0] <= position < function.body_span[1]
        ]
        constants = preprocessor._local_integral_constants_at(
            preprocessor._collect_local_integral_constant_bindings(
                code,
                owners,
                preprocessor._collect_local_type_alias_bindings(code, owners),
                preprocessor._materialization_constexpr_function_index(code),
                include_file_scope=True,
            ),
            position,
        )
        extents = [
            preprocessor._substitute_template_argument_static_constants(
                extent, constants
            )
            for extent in extents
        ]
    counted = []
    for extent in extents:
        folded, value = preprocessor._evaluate_static_integral_expression(extent)
        counted.append(str(value) if folded and value is not None else extent)
    return counted


def _declared_array(preprocessor, masked, name, position):
    """The array ``name`` that is visible at ``position``, or ``None``."""
    declarator = re.compile(
        rf"(?P<reference>\(\s*&\s*{name}\s*\)|(?<![\w.]){name})\s*(?=\[)"
    )
    for match in reversed(list(declarator.finditer(masked, 0, position))):
        element = _declared_type(masked, match)
        if element is None or not _visible(
            preprocessor, masked, match.start(), position
        ):
            continue
        # ``[[buffer(1)]]`` behind the declarator is no length.
        extents = [
            extent
            for extent in array_extents_at(masked, match.end())
            if not extent.startswith("[")
        ]
        if extents and not extents[0]:
            extents[0] = _initialized_length(preprocessor, masked, match.end())
        element = preprocessor._normalize_inferred_type(element)
        return ArrayArgument(extents, element or None) if all(extents) else None
    return None


def _declared_type(masked, match):
    """The type that stands before the name that ``match`` found, or ``None`` if that name is no declaration."""
    statement = masked[_statement_start(masked, match.start()) : match.start()]
    # ``float a[4], b[2];``: the type stands before the first name of the list.
    while statement.rstrip().endswith(","):
        first = _LIST_START.match(statement)
        if first is None or "(" in statement:
            break
        statement = first.group(1)
    word = _LAST_WORD.search(statement)
    if word is None or word.group(1) in _STATEMENT_WORDS:
        return None
    return statement.rpartition("(")[2].rpartition(",")[2].strip()


def _statement_start(masked, position):
    """Where the statement of ``position`` starts; the lists of the declarators before it belong to it."""
    depth = 0
    for index in range(position - 1, -1, -1):
        character = masked[index]
        if character == "}":
            # Only a list is followed by the next declarator.
            if not depth and not masked[index + 1 : position].lstrip().startswith(","):
                return index + 1
            depth += 1
        elif character == "{":
            if not depth:
                return index + 1
            depth -= 1
        elif character == ";" and not depth:
            return index + 1
    return 0


def _visible(preprocessor, masked, declared, position):
    """Whether the block or function that holds the declaration at ``declared`` holds ``position`` too."""
    braces = parentheses = 0
    for index in range(declared, position):
        character = masked[index]
        if character == "{":
            braces += 1
        elif character == "}":
            braces -= 1
            if braces < 0:
                return False
        elif character == "(":
            parentheses += 1
        elif character == ")":
            parentheses -= 1
            if parentheses < 0:
                # A parameter: its function's body follows the list.
                body = masked.find("{", index)
                end = masked.find(";", index)
                if body < 0 or 0 <= end < body:
                    return False
                close = preprocessor._find_matching_delimiter(masked, body, "{", "}")
                return close is not None and body < position < close
    return True


def _initialized_length(preprocessor, masked, position):
    """The length that the list of ``float a[] = {1, 2}`` gives, or an empty text."""
    initializer = re.compile(r"(?:\s*\[[^\[\]]*\])+\s*=?\s*(?=\{)").match(
        masked, position
    )
    if initializer is None:
        return ""
    close = preprocessor._find_matching_delimiter(masked, initializer.end(), "{", "}")
    if close is None:
        return ""
    values = preprocessor._split_top_level_commas(masked[initializer.end() + 1 : close])
    return str(sum(1 for value in values if value.strip()))


def element_types(
    argument_types: Sequence[str | None], arrays: Sequence[ArrayArgument | None]
) -> Sequence[str | None]:
    """``argument_types`` with the type of the elements for each of the ``arrays``."""
    if not arrays:
        return argument_types
    return [
        (
            (_EXTENTS.sub("", type_name) if type_name else array.element)
            if array
            else type_name
        )
        for type_name, array in zip(argument_types, arrays)
    ]


def deduced_extents(
    parameters: Sequence[str],
    arrays: Sequence[ArrayArgument | None],
    template_parameters: set[str],
) -> dict[str, str] | None:
    """The template parameters that name the lengths of the arrays a call passes; ``None`` if a length differs."""
    bindings: dict[str, str] = {}
    for parameter, given in zip(parameters, arrays):
        match = _REFERENCE.match(parameter.strip())
        if match is None or given is None:
            continue
        declared = array_extents_at(match["extents"], 0)
        if len(declared) != len(given.extents):
            return None
        for name, value in zip(declared, given.extents):
            if name in template_parameters:
                if bindings.setdefault(name, value) != value:
                    return None
            elif name.isdigit() and value.isdigit() and int(name) != int(value):
                return None
    return bindings
