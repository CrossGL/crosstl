"""The type of a Metal expression, for deducing the template arguments of a call.

``scale(p->count, 2)`` instantiates ``scale<int>`` because ``p->count`` is an ``int``. Project materialization works on
source text, so it needs the type of each call argument from its spelling. :func:`metal_expression_type` parses the
expression with C++ operator precedence ([expr]) and types it from

* the declared types of the names in scope,
* the fields of the structs in the source (:class:`MetalSourceTypes`), for ``buffer[i].light.color.x``,
* the results of the functions in the source and of the Metal standard library.

An operand without a known type leaves the whole expression untyped, and the caller then refuses the call. A wrong type
would silently convert the argument, so each rule names one exact result.
"""

from __future__ import annotations

import functools
import re
from types import MappingProxyType
from typing import Any, Iterator, Mapping, NamedTuple

from crosstl.backend.Metal.enum_declarations import (
    ENUM,
    arithmetic_base,
    enumerator_types,
)
from crosstl.backend.Metal.function_specialization import _normalize_metal_type_text
from crosstl.backend.Metal.narrow_float_constants import metal_predefined_constant_type
from crosstl.backend.Metal.operator_argument_types import (
    infer_conditional_type,
    infer_unary_sign_type,
)
from crosstl.backend.Metal.overload_precedence import exact_declaration_outranks
from crosstl.backend.Metal.scalar_literal_types import integer_literal_type
from crosstl.backend.Metal.text_scanners import mask_comments_and_literals
from crosstl.project.arithmetic_result_types import arithmetic_result_type
from crosstl.project.metal_library_result_types import library_result_type

__all__ = ["MetalSourceTypes", "MetalTypeEnvironment", "metal_expression_type"]

_ADDRESS_SPACES = (
    "constant",
    "device",
    "thread",
    "threadgroup",
    "threadgroup_imageblock",
    "ray_data",
    "object_data",
)
_SPACE_RE = re.compile(rf"\b(?:{'|'.join(_ADDRESS_SPACES)})\b")
_TOKEN_RE = re.compile(
    r"\s+"
    r"|(?P<number>(?:0[xX][0-9A-Fa-f]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[A-Za-z]*)"
    r"|(?P<name>(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*(?:template\s+)?[A-Za-z_]\w*)*)"
    r"|(?P<operator><<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|[-+*/%&|^!~<>=?:.,(\[{])"
)
_CLOSERS = {"(": ")", "[": "]", "{": "}"}
_ASSIGNMENTS = frozenset("= += -= *= /= %= &= |= ^= <<= >>=".split())
# The binary operators by precedence, lowest first ([expr.compound]).
_LEVELS = (
    frozenset({","}),
    _ASSIGNMENTS,
    frozenset({"?", ":"}),
    frozenset({"||"}),
    frozenset({"&&"}),
    frozenset({"|"}),
    frozenset({"^"}),
    frozenset({"&"}),
    frozenset({"==", "!="}),
    frozenset({"<", ">", "<=", ">="}),
    frozenset({"<<", ">>"}),
    frozenset({"+", "-"}),
    frozenset({"*", "/", "%"}),
)
_PRECEDENCE = {operator: level for level, row in enumerate(_LEVELS) for operator in row}
_BOOLEAN_OPERATORS = _LEVELS[3] | _LEVELS[4] | _LEVELS[8] | _LEVELS[9]
_ARITHMETIC_OPERATORS = frozenset("+ - * / % | & ^".split())
_NAMED_CASTS = frozenset({"static_cast", "reinterpret_cast", "const_cast", "as_type"})
_TYPE_WORDS = frozenset(
    _ADDRESS_SPACES + ("const", "volatile", "unsigned", "signed", "struct", "typename")
)
_MATRIX_RE = re.compile(r"(?P<scalar>half|float)(?P<columns>[2-4])x(?P<rows>[2-4])")
_CONSTRUCTIBLE_RE = re.compile(r"(?:u?int|float|half|bool)(?:[234](?:x[234])?)?")
_GLOBAL_CONSTANT_RE = re.compile(
    r"^[ \t]*(?P<type>(?:(?:static|constexpr|const|inline)\s+)*constant\b[^;=(){}\[\]]*?)"
    r"\b(?P<name>[A-Za-z_]\w*)[ \t]*(?P<extents>(?:\[[^\[\]]*\][ \t]*)*)"
    r"(?:\[\[[^\[\]]*\]\]\s*)?[=;{]",
    re.MULTILINE,
)
_SUFFIX_RE = re.compile(r"\+\+|--|(?:\.|->)\s*[A-Za-z_]\w*")
_SIZE_OPERATOR_RE = re.compile(r"(?:sizeof|alignof)\b")


class MetalSourceTypes:
    """The types that a source declares outside its functions."""

    def __init__(
        self,
        source: str = "",
        struct_fields: Mapping[str, Mapping[str, str]] | None = None,
    ):
        self.source = source
        self.struct_fields = {} if struct_fields is None else struct_fields
        self._constants: dict[str, str] | None = None
        self._defined: dict[str, bool] = {}
        self._structs: dict[str, Any] | None = None

    @functools.cached_property
    def code(self) -> str:
        """The source without its comments, where ``the naive floor(x / y), ...`` declares nothing."""
        return mask_comments_and_literals(self.source)

    @property
    def constants(self) -> Mapping[str, str]:
        """The type of each constant and enumerator at program scope that has one type in the whole source."""
        if self._constants is None:
            found: dict[str, str] = {}
            conflicting = set()
            for match in _GLOBAL_CONSTANT_RE.finditer(self.code):
                words = re.sub(
                    r"\b(?:static|constexpr|inline)\b", " ", match.group("type")
                )
                extents = re.sub(r"\s+", "", match.group("extents"))
                declared = _normalize_metal_type_text(words.strip() + extents)
                if declared in {"constant", "const constant", "constant const"}:
                    continue
                if found.setdefault(match.group("name"), declared) != declared:
                    conflicting.add(match.group("name"))
            self._constants = {
                **enumerator_types(self.code),
                **{
                    n: declared for n, declared in found.items() if n not in conflicting
                },
            }
        return self._constants

    @functools.cached_property
    def enum_bases(self) -> Mapping[str, str]:
        """The arithmetic bases of unambiguous unscoped enumeration names."""
        if "enum" not in self.source:
            return {}
        bases: dict[str, str] = {}
        seen = set()
        for match in ENUM.finditer(self.code):
            name = match["name"]
            if not name:
                continue
            if name in seen:
                bases.pop(name, None)
            elif (base := arithmetic_base(self.code, match)) is not None:
                bases[name] = base
            seen.add(name)
        return bases

    def structs(self, preprocessor: Any) -> Mapping[str, Any]:
        """The definitions of the source's concrete structures by name."""
        if self._structs is None:
            self._structs = {
                definition.name: definition
                for definition in preprocessor._concrete_struct_snapshot(self.source)
            }
        return self._structs

    def defines(self, function: str) -> bool:
        """Whether the source defines a function or function template of this name."""
        known = self._defined.get(function)
        if known is None:
            known = bool(
                re.search(
                    rf"[\w>&*]\s+{re.escape(function)}\s*\([^;{{}}]*\)\s*\{{",
                    self.code,
                )
            )
            self._defined[function] = known
        return known


class MetalReturnTypes(Mapping[str, str]):
    """One snapshot of the return types reachable during a materialization pass.

    Thousands of call sites can share a table. Use its token in environment
    keys so each lookup avoids copying, sorting and hashing the whole table.
    A new snapshot always gets a distinct token, even across overload changes.

    ``overloads`` holds the parameter types and the return type of each function whose name doesn't tell the type of
    a call, because overloads or templates share it.
    """

    def __init__(
        self,
        types: Mapping[str, str],
        overloads: Mapping[str, list[tuple[tuple[str, ...], str]]] | None = None,
    ):
        if overloads is None and isinstance(types, MetalReturnTypes):
            overloads = types.overloads
        self._types = MappingProxyType(dict(types))
        self.overloads = overloads or {}
        self.token = object()

    def of_call(
        self, preprocessor: Any, name: str, argument_types: list[str | None]
    ) -> str | None:
        """The result of the overload of ``name`` that takes each argument as it is, which no other one outranks."""
        results = {
            result
            for parameters, result in self.overloads.get(name, ())
            if len(parameters) == len(argument_types)
            and exact_declaration_outranks(preprocessor, argument_types, parameters)
        }
        return results.pop() if len(results) == 1 else None

    def __getitem__(self, name: str) -> str:
        return self._types[name]

    def __len__(self) -> int:
        return len(self._types)

    def __iter__(self) -> Iterator[str]:
        return iter(self._types)


class MetalTypeEnvironment(dict):
    """The declared type of each name in scope, the types that the source declares, and the aliases of the function."""

    def __init__(
        self,
        entries: Any = (),
        source_types: MetalSourceTypes | None = None,
        aliases: Mapping[str, str] | None = None,
    ):
        super().__init__(entries)
        self.source_types = source_types or MetalSourceTypes()
        self.aliases = dict(aliases or {})

    def copy(self) -> MetalTypeEnvironment:
        return MetalTypeEnvironment(self, self.source_types, self.aliases)


class _Operator(NamedTuple):
    text: str
    start: int
    end: int


class _Parsed(NamedTuple):
    """The operators of an expression outside brackets: the binary ones, and how its first operand starts."""

    binary: list[_Operator]
    prefix: str | None  # A prefix operator, or "cast" for `(T)x`.
    prefix_end: int


class _Typer:
    def __init__(
        self,
        preprocessor: Any,
        environment: Mapping[str, str],
        return_types: Mapping[str, str],
    ):
        self.pre = preprocessor
        self.environment = environment
        self.return_types = return_types
        self.source_types = getattr(environment, "source_types", None) or (
            MetalSourceTypes()
        )
        self.aliases = getattr(environment, "aliases", None) or {}

    # Reading an expression ------------------------------------------------------------------------------------------

    def _closing(self, text: str, opening: int) -> int | None:
        return self.pre._find_matching_delimiter(
            text, opening, text[opening], _CLOSERS[text[opening]]
        )

    def _template_arguments_end(self, text: str, opening: int) -> int | None:
        """The end of the template argument list at ``opening``, or None when ``<`` compares."""
        closing = self.pre._find_matching_angle(text, opening)
        if closing is None:
            return None
        following = text[closing + 1 :].lstrip()
        return closing + 1 if following.startswith(("(", "{", "::")) else None

    def _is_type(self, text: str) -> bool:
        """Whether a parenthesized ``text`` names a type rather than a value."""
        text = _normalize_metal_type_text(text)
        if not re.fullmatch(r"[A-Za-z_][\w:<>, ]*[*&]*(?: ?const)?", text):
            return False
        words = [word for word in text.rstrip("*& ").split() if word != "const"]
        if text[-1] in "*&" or _TYPE_WORDS & set(words):
            return True
        if len(words) != 1 or words[0] in self.environment:
            return False
        name = words[0].split("::")[-1]
        return self._is_type_name(words[0]) or (
            name not in self.source_types.constants and _looks_like_type_name(name)
        )

    def _written_type(self, text: str) -> str:
        """The type that ``text`` names, with the aliases of the function resolved."""
        if self.aliases:
            text = self.pre._replace_identifiers(text, self.aliases)
        return _normalize_metal_type_text(text)

    def _is_type_name(self, name: str) -> bool:
        return (
            name in self.aliases
            or self.pre._scalar_and_width(name) is not None
            or name.split("::")[-1] in self.source_types.struct_fields
            or _MATRIX_RE.fullmatch(name.split("::")[-1]) is not None
            or name.split("::")[-1] in self.source_types.structs(self.pre)
        )

    def parse(self, text: str) -> _Parsed | None:
        binary: list[_Operator] = []
        prefix, prefix_end = None, 0
        operand = False  # Whether the text up to here ends an operand.
        position = 0
        while position < len(text):
            match = _TOKEN_RE.match(text, position)
            if match is None:
                return None
            start, position = position, match.end()
            if match.group("number"):
                if operand:
                    return None
                operand = True
                continue
            if match.group("name"):
                if operand and not _continues_operand(text, start):
                    return None
                operand = True
                following = _skip_space(text, position)
                if text[following : following + 1] == "<":
                    end = self._template_arguments_end(text, following)
                    position = end if end is not None else position
                continue
            token = match.group("operator")
            if token is None:
                continue
            if token in _CLOSERS:
                closing = self._closing(text, start)
                if closing is None:
                    return None
                position = closing + 1
                if token == "(" and not operand:
                    following = text[position:].lstrip()
                    if (
                        following
                        and self._starts_operand(following)
                        and self._is_type(text[start + 1 : closing])
                    ):
                        if not binary and prefix is None:
                            prefix, prefix_end = "cast", position
                        continue
                elif not operand:
                    # ``[`` and ``{`` start no expression that has a type of its own.
                    return None
                operand = True
                continue
            if token in {".", "->"}:
                if not operand:
                    return None
                continue
            if token in {"++", "--"}:
                if not operand and not binary and prefix is None:
                    prefix, prefix_end = token, position
                continue
            if not operand:
                if token not in {"+", "-", "*", "&", "!", "~"}:
                    return None
                if not binary and prefix is None:
                    prefix, prefix_end = token, position
                continue
            if token not in _PRECEDENCE:
                return None
            binary.append(_Operator(token, start, position))
            operand = False
        return _Parsed(binary, prefix, prefix_end) if operand else None

    def _starts_operand(self, text: str) -> bool:
        return re.match(r"[\w(.~!*&+-]", text) is not None

    # Typing ---------------------------------------------------------------------------------------------------------

    def infer(self, expression: str) -> str | None:
        """The concrete type of an operand. An ``auto`` or ``decltype`` local that wasn't deduced has none."""
        inferred = self.type_of(expression)
        if inferred is None or re.search(r"\b(?:auto|decltype)\b", inferred):
            return None
        return inferred

    def type_of(self, expression: str) -> str | None:
        text = strip_parentheses(expression).rstrip(";").strip()
        if not text:
            return None
        literal = literal_type(text)
        if literal is not None:
            return literal
        parsed = self.parse(text)
        if parsed is None:
            return None
        if parsed.binary:
            return self._binary_type(text, parsed.binary)
        if parsed.prefix is not None:
            return self._prefix_type(text, parsed.prefix, parsed.prefix_end)
        return self._postfix_type(text)

    def _binary_type(self, text: str, operators: list[_Operator]) -> str | None:
        level = min(_PRECEDENCE[operator.text] for operator in operators)
        selected = [op for op in operators if _PRECEDENCE[op.text] == level]
        first = selected[0]
        if first.text == ",":
            return self.infer(text[selected[-1].end :])
        if first.text in _ASSIGNMENTS:
            return self.infer(text[: first.start])
        if first.text in {"?", ":"}:
            return infer_conditional_type(
                self.pre, text, self.infer, arithmetic_operand=self._arithmetic_operand
            )
        starts = [0, *(operator.end for operator in selected)]
        ends = [*(operator.start for operator in selected), len(text)]
        parts = [text[start:end].strip() for start, end in zip(starts, ends)]
        result = self._operand_type(parts[0], first.text)
        for operator, part in zip(selected, parts[1:]):
            result = self._combine(
                result, self._operand_type(part, operator.text), operator.text
            )
        return result

    def _operand_type(self, text: str, operator: str) -> str | None:
        """The type of an operand, with a local array decayed to a pointer where a pointer can stand."""
        inferred = self.infer(text)
        if inferred is not None and operator in {"+", "-"} and "[" in inferred:
            return self._decayed(text, inferred)
        return inferred

    def _decayed(self, text: str, array: str) -> str | None:
        match = re.fullmatch(r"(?P<element>[^\[\]*]+)\[[^\[\]]*\]", array.rstrip("& "))
        if match is None:
            return None
        element = match.group("element").strip()
        if _SPACE_RE.search(element):
            return f"{element}*"
        # Only a local array is known to live in thread storage. A member lives where its object does.
        return f"thread {element}*" if text in self.environment else None

    def _arithmetic_operand(self, value: str | None) -> str | None:
        """Keep bare enumerators typed until an operator requires a number."""
        if value is None or not self.source_types.enum_bases:
            return value
        base = self.source_types.enum_bases.get(_value_type(value))
        if base is None:
            return value
        return self.pre._promote_small_integral_scalar(base) or value

    def _combine(self, left: str | None, right: str | None, operator: str):
        left, right = self._arithmetic_operand(left), self._arithmetic_operand(right)
        if operator in _BOOLEAN_OPERATORS:
            return self._boolean_type(left, right)
        if operator in {"<<", ">>"}:
            return self._shift_type(left, right)
        product = self._matrix_product_type(left, right) if operator == "*" else None
        return product or arithmetic_result_type(self.pre, [left, right], operator)

    def _boolean_type(self, left: str | None, right: str | None) -> str | None:
        """A comparison or a logical operator on built-in values: ``bool``, or a vector of them."""
        if left is None or right is None:
            return None
        if "*" in left and "*" in right:
            return "bool"
        shapes = [
            self.pre._scalar_and_width(_value_type(side)) for side in (left, right)
        ]
        if None in shapes:
            return None
        width = max(shape[1] for shape in shapes)
        return "bool" if width == 1 else f"bool{width}"

    def _shift_type(self, left: str | None, right: str | None) -> str | None:
        """A shift has the promoted type of its left operand ([expr.shift]/1)."""
        if left is None or right is None:
            return None
        value, count = (
            self.pre._scalar_and_width(_value_type(side)) for side in (left, right)
        )
        integral = self.pre._METAL_INTEGRAL_SCALAR_TYPES
        if value is None or count is None:
            return None
        if value[0] not in integral or count[0] not in integral:
            return None
        if value[1] != 1:
            return _value_type(left) if count[1] in {1, value[1]} else None
        if count[1] != 1:
            return None
        return self.pre._promote_small_integral_scalar(_value_type(left))

    def _matrix_product_type(self, left: str | None, right: str | None) -> str | None:
        """``matrix * vector``, ``vector * matrix`` and ``matrix * scalar`` (MSL section 2.3.2)."""
        if left is None or right is None or "*" in left + right:
            return None
        sides = [_value_type(left).split("::")[-1], _value_type(right).split("::")[-1]]
        matrices = [_MATRIX_RE.fullmatch(side) for side in sides]
        if not any(matrices):
            return None
        first, second = matrices
        if first and second:
            if (
                first["scalar"] != second["scalar"]
                or first["columns"] != second["rows"]
            ):
                return None
            return f"{first['scalar']}{second['columns']}x{first['rows']}"
        matrix = first or second
        other = self.pre._scalar_and_width(sides[1 if first else 0])
        if other is None or other[0] != matrix["scalar"]:
            return None
        if other[1] == 1:
            return matrix.group()
        taken, given = ("columns", "rows") if first else ("rows", "columns")
        if other[1] != int(matrix[taken]):
            return None
        return f"{matrix['scalar']}{matrix[given]}"

    def _prefix_type(self, text: str, prefix: str, end: int) -> str | None:
        operand = text[end:].strip()
        if prefix == "cast":
            opening = text.index("(")
            return self._written_type(text[opening + 1 : end - 1])
        if prefix == "*":
            return self._pointee_type(operand)
        if prefix == "&":
            return self._address_type(operand)
        if prefix in {"++", "--"}:
            return self.infer(operand)
        if prefix in {"+", "-"}:
            return infer_unary_sign_type(
                self.pre, text, lambda arg: self._arithmetic_operand(self.infer(arg))
            )
        inferred = self._arithmetic_operand(self.infer(operand))
        if prefix == "!":
            return self._boolean_type(inferred, inferred)
        return self._shift_type(inferred, "int")

    def _pointee_type(self, operand: str) -> str | None:
        pointer = self._operand_type(operand, "+")
        if pointer is None:
            return None
        # One pointer level that names its address space. Unqualified and multi-level pointers stay untyped rather
        # than guessing which storage the dereference reads.
        return self.pre._pointer_pointee_value_type(_unreferenced(pointer))

    def _address_type(self, operand: str) -> str | None:
        operand = strip_parentheses(operand)
        if re.fullmatch(r"[A-Za-z_]\w*", operand):
            declared = self.environment.get(operand)
            return f"{_unreferenced(declared)}*" if declared else None
        value = self.infer(operand)
        root = self._storage_type(operand)
        if value is None or root is None or re.search(r"[*&\[]", value):
            return None
        space = _SPACE_RE.search(root)
        if space is None and "*" in root:
            return None
        const = "const " if re.search(r"\bconst\b", root) else ""
        return f"{const}{space.group() if space else 'thread'} {_value_type(value)}*"

    def _storage_type(self, operand: str) -> str | None:
        """The declared type that tells where the object ``operand`` names is stored: of its last pointer or its root."""
        links = self._links(operand)
        if links is None:
            return None
        spelled, suffixes = links
        for index in range(len(suffixes), 0, -1):
            if suffixes[index - 1][0] == ".":
                continue
            base = spelled + "".join(suffixes[: index - 1])
            declared = self.infer(base)
            if declared is None:
                return None
            if "*" in declared:
                return declared
        if spelled.startswith("("):
            inner = strip_parentheses(spelled)
            if inner.startswith("*"):
                return self.infer(inner[1:])
            return self._storage_type(inner)
        if suffixes and suffixes[0][0] == "(":
            return None
        return self.environment.get(spelled) or self.source_types.constants.get(spelled)

    def _links(self, text: str) -> tuple[str, list[str]] | None:
        """The primary expression of a postfix expression, and the suffixes applied to it in order."""
        if text.startswith("("):
            closing = self._closing(text, 0)
            if closing is None:
                return None
            position = closing + 1
        else:
            name = _TOKEN_RE.match(text)
            if name is None or not name.group("name"):
                return None
            position = name.end()
            following = _skip_space(text, position)
            if text[following : following + 1] == "<":
                position = self._template_arguments_end(text, following) or position
        primary, suffixes = text[:position].strip(), []
        while True:
            position = _skip_space(text, position)
            if position >= len(text):
                return primary, suffixes
            if text[position] in _CLOSERS:
                closing = self._closing(text, position)
                if closing is None or (
                    text[position] == "[" and not text[position + 1 : closing].strip()
                ):
                    return None
                suffixes.append(text[position : closing + 1])
                position = closing + 1
                continue
            suffix = _SUFFIX_RE.match(text, position)
            if suffix is None:
                return None  # `Owner<T>::name` is not typed.
            suffixes.append(re.sub(r"\s+", "", suffix.group()))
            position = suffix.end()

    def _postfix_type(self, text: str) -> str | None:
        links = self._links(text)
        if links is None:
            return None
        primary, suffixes = links
        remaining = suffixes
        if primary.startswith("("):
            current = self.infer(primary)
        elif suffixes and suffixes[0][0] in "({":
            current = self._call_type(primary, suffixes[0])
            remaining = suffixes[1:]
        else:
            current = self._name_type(primary)
        spelled = primary
        index = 0
        while index < len(remaining):
            suffix = remaining[index]
            spelled += suffix
            index += 1
            if suffix[0] in ".-" and suffix[1:2] not in {"-"}:
                if index < len(remaining) and remaining[index][0] == "(":
                    method = suffix.lstrip(".->")
                    current = _texture_method_type(
                        self.pre, current, method
                    ) or self._object_call_type(current, method, remaining[index])
                    index += 1
                else:
                    current = self.environment.get(spelled) or self._member_type(
                        current, suffix
                    )
            elif suffix[0] == "[":
                current = self._element_type(current)
            elif suffix not in {"++", "--"}:
                return None
            if current is None:
                return None
        return current

    def _name_type(self, name: str) -> str | None:
        declared = self.environment.get(name)
        if declared is not None:
            # A `device float* thread& p` is an lvalue of type `device float*` ([expr.type]/1).
            return _POINTER_REFERENCE_RE.sub("*", declared)
        name = name.lstrip(": ")
        return self.source_types.constants.get(name) or metal_predefined_constant_type(
            name
        )

    def _member_type(self, owner: str | None, suffix: str) -> str | None:
        """The type of ``owner.member`` or ``owner->member``."""
        if owner is None:
            return None
        arrow, member = suffix.startswith("->"), suffix.lstrip(".->")
        value = _unreferenced(owner)
        if arrow:
            if not value.endswith("*"):
                return None
            value = value[:-1]
        value = _value_type(value)
        if re.search(r"[*&\[]", value):
            return None
        fields = self._fields(value)
        if fields is not None:
            return fields.get(member)
        return vector_member_type(self.pre, value, member)

    def _fields(self, name: str) -> Mapping[str, str] | None:
        structs = self.source_types.struct_fields
        fields = structs.get(name) or structs.get(name.split("::")[-1])
        if fields is not None or "<" not in name:
            return fields
        # `Pair<float>` names the struct that its template was materialized as.
        compact = re.sub(r"\s+", "", name)
        materialized = getattr(self.pre, "_materialized_struct_specializations", {})
        for struct, (template, arguments) in materialized.items():
            if re.sub(r"\s+", "", f"{template}<{','.join(arguments)}>") == compact:
                return structs.get(struct)
        return None

    def _element_type(self, container: str | None) -> str | None:
        if container is None:
            return None
        container = _unreferenced(container)
        element = self.pre._subscript_declared_element_type(container)
        if element is not None:
            return element if re.search(r"[*\[]", element) else _value_type(element)
        value = _value_type(container)
        if value.endswith("*"):
            return value[:-1].strip() or None
        matrix = _MATRIX_RE.fullmatch(value.split("::")[-1])
        if matrix is not None:
            return f"{matrix['scalar']}{matrix['rows']}"
        shape = self.pre._scalar_and_width(value)
        return shape[0] if shape is not None and shape[1] != 1 else None

    # Calls and constructions ----------------------------------------------------------------------------------------

    def _object_call_type(
        self, owner: str | None, method: str | None, group: str
    ) -> str | None:
        """The type of ``object.method(...)``, or of ``object(...)`` without a ``method``, for an object of ``owner``."""
        if owner is None:
            return None
        structs = self.source_types.structs(self.pre)
        name = _value_type(owner).removesuffix("*").strip()
        struct = structs.get(name) or structs.get(name.split("::")[-1])
        if struct is None:
            return None
        arguments = [
            self.infer(argument)
            for argument in self.pre._split_top_level_commas(group[1:-1])
            if argument.strip()
        ]
        result = self.pre._member_call_result_type(struct, method, arguments, structs)
        if result is None:
            return self._lowered_member_type(
                struct.name, method, [struct.name, *arguments]
            )
        return self.pre._canonicalize_struct_scoped_type(result, struct, structs)

    def _lowered_member_type(
        self, struct: str, method: str | None, arguments: list[str | None]
    ) -> str | None:
        """The type of a member call whose member is a function already: ``Scale__more(s).get(1)``."""
        name = f"{struct}__{method or 'operator_call'}"
        declared = self.return_types.get(name)
        if declared or not isinstance(self.return_types, MetalReturnTypes):
            return declared
        results = {
            result
            for parameters, result in self.return_types.overloads.get(name, ())
            if len(parameters) == len(arguments)
        }
        if len(results) == 1:
            return results.pop()
        return self.return_types.of_call(self.pre, name, arguments)

    def _call_type(self, callee: str, group: str) -> str | None:
        name, _, rest = callee.partition("<")
        name = name.strip()
        if group[0] == "(" and name in self.environment:
            # A name in scope hides the functions of its name, so this calls an object.
            return self._object_call_type(self.environment[name], None, group)
        arguments = [
            argument.strip()
            for argument in self.pre._split_top_level_commas(group[1:-1])
            if argument.strip()
        ]
        if group[0] == "{":
            rendered = self._written_type(callee)
            known = not arguments or self._is_type_name(rendered)
            return rendered if known else None
        if name in _NAMED_CASTS:
            return self._written_type(rest.rstrip()[:-1]) if rest else None
        if _SIZE_OPERATOR_RE.fullmatch(name):
            return "ulong"
        short = name.split("::")[-1].strip()
        declared = self.return_types.get(short)
        if declared:
            return declared
        if (
            not rest
            and isinstance(self.return_types, MetalReturnTypes)
            and short in self.return_types.overloads
        ):
            chosen = self.return_types.of_call(
                self.pre, short, [self.infer(argument) for argument in arguments]
            )
            if chosen is not None:
                return chosen
        rendered = self._written_type(callee)
        if self._is_type_name(rendered):
            return rendered
        if not rest and not self.source_types.defines(short):
            library = library_result_type(self.pre, name, arguments, self.infer)
            if library is not None:
                return library
        if self.source_types.defines(short) or not _looks_like_type_name(short):
            return None
        return rendered


def _continues_operand(text: str, position: int) -> bool:
    """Whether the name at ``position`` continues an operand: after ``.`` or ``->``, or as ``Owner<T>::name``."""
    before = text[:position].rstrip()
    return before.endswith((".", "->")) or (
        before.endswith(">") and text.startswith("::", position)
    )


def _skip_space(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


_POINTER_REFERENCE_RE = re.compile(
    r"\*\s*(?:(?:const|volatile)\s+)*(?:(?:thread|threadgroup|device|constant)\s*)?&\s*\Z"
)


def _unreferenced(type_text: str) -> str:
    text = re.sub(r"\s*&+\s*$", "", type_text).strip()
    return re.sub(r"\*(?:\s*\b(?:const|volatile)\b)+\s*$", "*", text)


def _value_type(type_text: str) -> str:
    text = re.sub(r"\b(?:const|constexpr|volatile)\b", " ", _unreferenced(type_text))
    return _normalize_metal_type_text(_SPACE_RE.sub(" ", text))


def _looks_like_type_name(name: str) -> bool:
    return (
        _CONSTRUCTIBLE_RE.fullmatch(name) is not None
        or name.endswith("_t")
        or (name[:1].isupper() and not name.isupper())
    )


def _texture_method_type(pre: Any, owner: str | None, method: str) -> str | None:
    """The result of reading a texture: four components, or one of a depth texture (MSL section 6.12)."""
    if owner is None:
        return None
    match = re.match(
        r"(?:metal::)?(?P<kind>texture|depth)\w*<\s*(?P<scalar>\w+)", _value_type(owner)
    )
    if match is None:
        return None
    if re.fullmatch(
        r"get_(?:width|height|depth|array_size|num_mip_levels|num_samples)", method
    ):
        return "uint"
    if method not in {"sample", "read", "gather"}:
        return None
    if match["kind"] == "depth" and method != "gather":
        return match["scalar"]
    return f"{match['scalar']}4"


def strip_parentheses(expression: str) -> str:
    """``expression`` without the parentheses around all of it."""
    text = expression.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for index, character in enumerate(text):
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0:
                    break
        if index != len(text) - 1:
            break
        text = text[1:-1].strip()
    return text


def vector_member_type(pre: Any, type_text: str, member: str) -> str | None:
    """The type of a component or swizzle of a vector."""
    shape = pre._scalar_and_width(type_text)
    if shape is None or shape[1] not in {2, 3, 4} or not 1 <= len(member) <= 4:
        return None
    scalar, width = shape
    if not any(set(member) <= set(names[:width]) for names in ("xyzw", "rgba")):
        return None
    return scalar if len(member) == 1 else f"{scalar}{len(member)}"


def literal_type(expression: str) -> str | None:
    text = expression.strip()
    if text in {"true", "false"}:
        return "bool"
    if re.fullmatch(r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?[fF]?", text):
        return "float"
    if re.fullmatch(r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?[hH]", text):
        return "half"
    return integer_literal_type(text)


def top_level_operands(
    preprocessor: Any, expression: str, operator: str
) -> Iterator[str]:
    """The operands that ``operator`` joins outside brackets, or nothing when it joins none."""
    parsed = _Typer(preprocessor, {}, {}).parse(expression)
    selected = [op for op in parsed.binary if op.text == operator] if parsed else []
    start = 0
    for operation in selected:
        yield expression[start : operation.start].strip()
        start = operation.end
    if selected:
        yield expression[start:].strip()


def metal_expression_type(
    preprocessor: Any,
    expression: str,
    type_environment: Mapping[str, str],
    return_types: Mapping[str, str],
) -> str | None:
    """The type of ``expression``, or None. A name declared ``auto`` has the type ``auto``."""
    return _Typer(preprocessor, type_environment, return_types).type_of(expression)
