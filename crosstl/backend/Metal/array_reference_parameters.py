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
from bisect import bisect_left
from functools import lru_cache
from typing import Any, Mapping, NamedTuple, Sequence

from .array_element_receivers import array_extents_at
from .identifier_index import identifier_index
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
_BRACKET = re.compile(r"\s*(?=\[)")
_REFERENCE_START = re.compile(r"\(\s*&\s*\Z")
_REFERENCE_END = re.compile(r"\s*\)\s*(?=\[)")
_COMMA = re.compile(r"\s*,")
_NESTING = re.compile(r"[{}()]")
_BRACE = re.compile(r"[{}]")
_LAST_WORD = re.compile(r"(?:([A-Za-z_]\w*)|>)\s*$")
# Characters that make the name behind them a part of another word or a member.
_JOINED = frozenset("0123456789.")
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
    for declaration in _array_declarations(masked).before(name, position):
        if not declaration.visible_at(position):
            continue
        # ``[[buffer(1)]]`` behind the declarator is no length.
        extents = [
            extent
            for extent in array_extents_at(masked, declaration.end)
            if not extent.startswith("[")
        ]
        if extents and not extents[0]:
            extents[0] = _initialized_length(preprocessor, masked, declaration.end)
        element = preprocessor._normalize_inferred_type(declaration.element)
        return ArrayArgument(extents, element or None) if all(extents) else None
    return None


class _ArrayDeclaration:
    """A declarator ``name[`` or ``(&name)[`` of ``masked`` from ``start``, whose bracket is at ``end``."""

    __slots__ = ("_masked", "_scope", "element", "end", "start")

    def __init__(self, masked, start, end, element):
        self._masked, self._scope = masked, None
        self.start, self.end, self.element = start, end, element

    def visible_at(self, position):
        """Whether the block or function that holds the declaration holds the later ``position`` too."""
        if self._scope is None:
            self._scope = list(_scope(self._masked, self.start))
        return any(first <= position < last for first, last in self._scope)


class _ArrayDeclarations:
    """The array declarations of one text, looked up once for each name."""

    def __init__(self, masked):
        self.masked = masked
        self.of_name = {}

    def before(self, name, position):
        """The declarations of ``name`` that end before ``position``, the last one first."""
        if name not in self.of_name:
            found = list(self._find(name))
            self.of_name[name] = [declaration.end for declaration in found], found
        ends, declarations = self.of_name[name]
        return reversed(declarations[: bisect_left(ends, position)])

    def _find(self, name):
        masked = self.masked
        for start, _name in identifier_index(masked).places([name]):
            subscript = _BRACKET.match(masked, start + len(name))
            if subscript is not None and masked[start - 1 : start] not in _JOINED:
                reference = None
            else:
                subscript = _REFERENCE_END.match(masked, start + len(name))
                reference = _REFERENCE_START.search(masked, max(0, start - 80), start)
                if subscript is None or reference is None:
                    continue
                start = reference.start()
            element = _declared_type(masked, start)
            if element is not None:
                yield _ArrayDeclaration(masked, start, subscript.end(), element)


# A round of the materialization asks about one text, and the next round about another one.
_array_declarations = lru_cache(maxsize=4)(_ArrayDeclarations)


def _declared_type(masked, start):
    """The type that stands before the declarator at ``start``, or ``None`` if a use of the name stands there."""
    before = start
    while before and masked[before - 1].isspace():
        before -= 1
    last = masked[before - 1 : before]
    if not (last.isalnum() or last and last in "_>,"):
        return None
    if masked.endswith("->", 0, before):
        return None
    statement = masked[_statement_start(masked, start) : start]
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
    depth, index = 0, position
    while True:
        # The nearest of the three, each looked for behind the one before.
        end = index
        index = masked.rfind(";", 0, end)
        index = max(index, masked.rfind("{", index + 1, end))
        index = max(index, masked.rfind("}", index + 1, end))
        if index < 0:
            return 0
        if masked[index] == "}":
            # Only a list is followed by the next declarator.
            if not depth and _COMMA.match(masked, index + 1, position) is None:
                return index + 1
            depth += 1
        elif masked[index] == "{":
            if not depth:
                return index + 1
            depth -= 1
        elif not depth:
            return index + 1


def _scope(masked, declared):
    """The spans of ``masked`` that see the declaration at ``declared``."""
    braces = parentheses = 0
    for match in _NESTING.finditer(masked, declared):
        character, index = match.group(), match.start()
        if character == "{":
            braces += 1
        elif character == "}":
            braces -= 1
            if braces < 0:
                yield declared, index + 1
                return
        elif character == "(":
            parentheses += 1
        else:
            parentheses -= 1
            if parentheses < 0:
                # A parameter: its function's body follows the list.
                yield declared, index + 1
                body = masked.find("{", index)
                end = masked.find(";", index, body + 1)
                if body >= 0 and end < 0:
                    yield body + 1, _block_end(masked, body)
                return
    yield declared, len(masked) + 1


def _block_end(masked, start):
    """Where the block that opens at ``start`` closes; ``start`` if it does not."""
    depth = 0
    for match in _BRACE.finditer(masked, start):
        depth += 1 if match.group() == "{" else -1
        if not depth:
            return match.start()
    return start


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
