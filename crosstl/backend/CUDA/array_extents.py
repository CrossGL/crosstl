"""Constant array extents in the CUDA and HIP importers.

CUDA and HIP size arrays with integral constant expressions: ``float t[N]``, ``float s[N * 2]``,
``__shared__ float tile[TILE][TILE + 1]``, where ``N`` and ``TILE`` are ``constexpr`` or ``const`` integers declared
at namespace or block scope ([dcl.array]/1: a converted constant expression). The importers wrote such an extent as
an invented identifier (``array<f32, N_mul_2>``, ``array<f32, cuda_array_extent_32_plus_1>``) that no program
declares, and a bare constant (``array<f32, N>``) as a name the CrossGL parser reads as a type, so every target
refused the array.

:class:`IntegerConstants` records the value of each integral constant as the importer visits its declaration, in the
importer's block scopes, so a later declaration of the same name (a parameter, a local variable, a template value
parameter) hides it as C++ does. :func:`crossgl_array_extent` folds an extent to its value with C++ integer
arithmetic ([expr.mul]/4: division truncates toward zero), so the array has the same length in every target. An
extent of names the importer cannot evaluate, such as ``K * 2`` for a template value parameter ``K``, is written as
the expression (:func:`expression_extent`), which CrossGL substitutes and every target sizes. Any other extent
(a qualified name, a template-id, ``sizeof``) is refused with a typed import refusal; before, the importers wrote
it as an identifier that no program declares, which the target compilers rejected.
"""

from __future__ import annotations

import copy
import re
from contextlib import contextmanager

from ..common_ast import (
    BinaryOpNode,
    BlockNode,
    CastNode,
    DesignatedInitializerNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    ReturnNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .function_templates import template_parameters
from .integer_types import (
    BOOL,
    INT,
    SIZE,
    UNSIGNED,
    TypedText,
    _NotConstant,
    binary_result,
    common_type,
    converted,
    integer_type,
    literal,
    unary_result,
    variable_type,
    wrapped,
)

__all__ = [
    "IntegerConstants",
    "assertion_at_import",
    "crossgl_array_extent",
    "declare_enumerators",
    "expression_extent",
    "extent_identifier",
    "fold_integer_constant",
    "integer_expression_type",
    "integral_constant_declaration_value",
    "size_unsized_array_declaration",
    "undeclared_extent_names",
]

_UNSIGNED_WORDS = frozenset(
    {"unsigned", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "uint"}
)
_DECLARATION_QUALIFIERS = frozenset(
    {"const", "constexpr", "static", "inline", "volatile", "__device__", "__host__"}
)
_TOKEN = re.compile(
    r"\s*(?:(?P<number>0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+)(?P<suffix>[uUlL]*)"
    r"|(?P<name>(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)"
    r"|(?P<op><<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!<>()?:,]))"
)
_BINARY_PRECEDENCE = {
    "||": 1,
    "&&": 2,
    "|": 3,
    "^": 4,
    "&": 5,
    "==": 6,
    "!=": 6,
    "<": 7,
    ">": 7,
    "<=": 7,
    ">=": 7,
    "<<": 8,
    ">>": 8,
    "+": 9,
    "-": 9,
    "*": 10,
    "/": 10,
    "%": 10,
}
_CAST_CALLS = re.compile(
    r"(?:static_cast<\s*)?(?P<type>(?:unsigned\s+|signed\s+)?(?:char|short|int|long(?:\s+long)?)"
    r"|bool|unsigned|size_t|u?int(?:8|16|32|64)_t)(?:\s*>)?"
)
# The largest extent folded: a 32-bit signed int, the widest array index every target takes.
_MAX_EXTENT = 2**31 - 1
# Up to here every number type but the smallest holds each integer.
_MAX_EXACT = 2**24


class _VolatileRead(_NotConstant):
    """The expression reads the ``volatile`` variable that the message names, which no constant can ([expr.const])."""


class IntegerConstants:
    """The integral constants in scope where the importer is, by name; ``None`` marks a name that is not one."""

    has_types_only = False

    def __init__(self, functions=()):
        self.scopes = [{}]
        # The names in each scope that are ``volatile`` variables.
        self.volatile = [set()]
        # The ``constexpr`` functions of the program by their unqualified name, ``None`` for an overloaded one.
        self.functions = {}
        for function in functions or ():
            if "constexpr" in (getattr(function, "qualifiers", None) or ()):
                name = str(getattr(function, "name", "")).rsplit("::", 1)[-1]
                self.functions[name] = None if name in self.functions else function

    def types_only(self):
        """The same constants for an operand that is not evaluated, where a call only has a type."""
        inner = copy.copy(self)
        inner.has_types_only = True
        return inner

    def new_scope(self):
        """Start a function or class scope that sees the program declarations but no caller locals."""
        inner = IntegerConstants()
        inner.functions = self.functions
        inner.scopes = [self.scopes[0], {}]
        inner.volatile = [self.volatile[0], set()]
        return inner

    def push(self):
        self.scopes.append({})
        self.volatile.append(set())

    def pop(self):
        if len(self.scopes) > 1:
            self.scopes.pop()
            self.volatile.pop()

    @contextmanager
    def record(self, node):
        """The scope of a structure: the value parameters of a template may size its arrays, and hide constants."""
        self.push()
        for parameter in template_parameters(node) or ():
            self.declare(parameter.name)
        try:
            yield
        finally:
            self.pop()

    def declare(self, name, value=None, kind=None, is_volatile=False):
        """Record ``name`` in the innermost scope: a value with its type, or ``None`` when it hides one.

        ``kind`` is the integer type of a variable whose value is not known, or ``None``.
        """
        if isinstance(name, str) and name:
            self.volatile[-1].discard(name)
            if is_volatile:
                self.volatile[-1].add(name)
            if value is None and kind is not None:
                value = None, kind
            self.scopes[-1][name] = value

    def declaration(self, name):
        """The value and the type of ``name``, of which the value can be ``None``, or ``None`` when neither is known."""
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def lookup(self, name):
        """The value of the constant ``name`` and its type, or ``None``."""
        found = self.declaration(name)
        return None if found is None or found[0] is None else found

    def is_volatile(self, name):
        for scope, volatile in zip(reversed(self.scopes), reversed(self.volatile)):
            if name in scope:
                return name in volatile
        return False

    def declares(self, name):
        """Whether a declaration of ``name`` (a constant, variable, parameter or enumerator) is in scope."""
        return any(name in scope for scope in self.scopes)


def _literal(number, suffix):
    base = 10
    digits = number
    if number[:2] in ("0x", "0X"):
        base, digits = 16, number[2:]
    elif number[:2] in ("0b", "0B"):
        base, digits = 2, number[2:]
    elif len(number) > 1 and number.startswith("0"):
        base = 8
    try:
        value = int(digits, base)
    except ValueError as error:
        raise _NotConstant from error
    return literal(value, suffix, is_decimal=base == 10)


# The fundamental types of CUDA and HIP on 64-bit Linux and Windows devices; ``long`` differs between them.
_TYPE_SIZES = {
    **dict.fromkeys(("bool", "char", "int8_t", "uint8_t"), 1),
    **dict.fromkeys(("short", "int16_t", "uint16_t", "half", "__half"), 2),
    **dict.fromkeys(("int", "float", "int32_t", "uint32_t"), 4),
    **dict.fromkeys(("double", "long", "int64_t", "uint64_t", "size_t"), 8),
}


class _TextEvaluator:
    def __init__(self, text, constants):
        self.tokens = []
        position = 0
        text = text.strip()
        while position < len(text):
            match = _TOKEN.match(text, position)
            if match is None or match.end() == position:
                raise _NotConstant
            self.tokens.append(match)
            position = match.end()
        self.index = 0
        self.constants = constants

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take_op(self, op):
        token = self.peek()
        if token is not None and token.group("op") == op:
            self.index += 1
            return True
        return False

    def evaluate(self):
        value = self.conditional()
        if self.peek() is not None:
            raise _NotConstant
        return value

    def conditional(self):
        condition = self.binary(1)
        if not self.take_op("?"):
            return condition
        true_value = self.conditional()
        if not self.take_op(":"):
            raise _NotConstant
        return _chosen(condition, true_value, self.conditional())

    def binary(self, minimum):
        left = self.unary()
        while True:
            token = self.peek()
            op = token.group("op") if token is not None else None
            precedence = _BINARY_PRECEDENCE.get(op)
            if precedence is None or precedence < minimum:
                return left
            self.index += 1
            right = self.binary(precedence + 1)
            left = binary_result(op, left, right)

    def unary(self):
        token = self.peek()
        if token is not None and token.group("op") in ("-", "+", "~", "!"):
            self.index += 1
            return unary_result(token.group("op"), self.unary())
        return self.primary()

    def size(self):
        """The bytes of the type or of the constant in ``sizeof(unsigned int)``."""
        words = []
        if not self.take_op("("):
            raise _NotConstant
        while not self.take_op(")"):
            token = self.peek()
            if token is None or token.group("name") is None:
                raise _NotConstant
            words.append(token.group("name"))
            self.index += 1
        if len(words) == 1 and self.constants is not None:
            known = self.constants.declaration(words[0])
            if known is not None and known[1] is not None:
                return known[1].size
            if self.constants.declares(words[0]):
                raise _NotConstant
        kinds = [word for word in words if word in _TYPE_SIZES]
        if not kinds and set(words) <= {"unsigned", "signed"} and words:
            return _TYPE_SIZES["int"]
        rest = set(words) - set(kinds) - {"const", "unsigned", "signed"}
        if not kinds or rest:
            raise _NotConstant
        # ``short int`` and ``long long int`` have the size of their first word, ``long double`` none on a device.
        if "long" in kinds and "double" in kinds:
            raise _NotConstant
        return _TYPE_SIZES[next((k for k in kinds if k != "int"), "int")]

    def primary(self):
        token = self.peek()
        if token is None:
            raise _NotConstant
        self.index += 1
        if token.group("number") is not None:
            return _literal(token.group("number"), token.group("suffix"))
        if token.group("op") == "(":
            value = self.conditional()
            if not self.take_op(")"):
                raise _NotConstant
            return value
        name = token.group("name")
        if name is None:
            raise _NotConstant
        if name in ("true", "false"):
            return int(name == "true"), BOOL
        if name == "sizeof":
            return self.size(), SIZE
        function = getattr(self.constants, "functions", {}).get(
            name.rsplit("::", 1)[-1]
        )
        if function is not None and self.take_op("("):
            arguments = []
            while not self.take_op(")"):
                if arguments and not self.take_op(","):
                    raise _NotConstant
                arguments.append(self.conditional())
            return _call_value(function, arguments, self.constants)
        value = None
        if self.constants is not None:
            # Of an operand that is not evaluated, only the type counts.
            only_type = getattr(self.constants, "has_types_only", False)
            find = self.constants.declaration if only_type else self.constants.lookup
            value = find(name)
            if value is None and self.constants.is_volatile(name):
                raise _VolatileRead(name)
        if value is None:
            raise _NotConstant
        return value


def integer_expression_type(text, kinds):
    """The type of the integer expression ``text`` whose names have the types ``kinds``, or ``None``."""
    constants = IntegerConstants()
    for name, kind in kinds.items():
        constants.declare(name, kind=kind)
    try:
        return _TextEvaluator(text, constants.types_only()).evaluate()[1]
    except (_NotConstant, RecursionError):
        return None


def _unqualified(text):
    return " ".join(
        word for word in str(text).split() if word not in _DECLARATION_QUALIFIERS
    )


def _chosen(condition, true_value, false_value):
    """The value of ``c ? a : b``, whose type both operands give ([expr.cond])."""
    kinds = true_value[1], false_value[1]
    if None in kinds:
        if condition[0] is None:
            raise _NotConstant
        return _of_unknown_type((true_value if condition[0] else false_value)[0])
    kind = kinds[0] if kinds[0] == kinds[1] else common_type(*kinds)
    value = None
    if condition[0] is not None:
        value = (true_value if condition[0] else false_value)[0]
    return wrapped(value, kind), kind


def _of_unknown_type(value):
    """The constant ``value`` that is converted to a type that is not known, which can be a ``float``."""
    if value is None or not 0 <= value <= _MAX_EXACT:
        raise _NotConstant
    return value, None


def _typed_value(text, constants):
    """The constant that ``text`` gives with the type of its template parameter."""
    known = _TextEvaluator(text, constants).evaluate()
    kind = integer_type(_unqualified(text.vtype))
    if kind is not None:
        return wrapped(known[0], kind), kind
    # The type of an enumerator is known with its name, and that of another value is not.
    return known if re.match(r"[A-Za-z_:]", text) else (known[0], None)


def _call_value(function, arguments, constants):
    """The value a ``constexpr`` function returns for constant ``arguments``, nodes or values ([dcl.constexpr]).

    Its body may declare constants, test them with ``if`` and return. Anything else is not evaluated.
    """
    if constants.has_types_only:
        kind = integer_type(_unqualified(function.return_type))
        if kind is None:
            raise _NotConstant
        return None, kind
    parameters = function.params or []
    if len(parameters) != len(arguments) or function.body is None:
        raise _NotConstant
    inner = constants.new_scope()
    for parameter, argument in zip(parameters, arguments):
        value = (
            argument
            if isinstance(argument, tuple)
            else _evaluate_node(argument, constants)
        )[0]
        # A parameter in a HIP program is a dictionary.
        is_node = not isinstance(parameter, dict)
        name = parameter.name if is_node else parameter.get("name")
        text = parameter.vtype if is_node else parameter.get("type")
        known = converted(value, _unqualified(text))
        if known[0] is None:
            raise _NotConstant
        if _is_volatile(text, getattr(parameter, "qualifiers", None)):
            inner.declare(name, kind=known[1], is_volatile=True)
        else:
            inner.declare(name, known)
    result = _returned(function.body, inner)
    if result is None:
        raise _NotConstant
    return converted(result[0], _unqualified(function.return_type))


def _is_volatile(vtype, qualifiers=None):
    return "volatile" in (*str(vtype).split(), *map(str, qualifiers or ()))


def _first_value(node, constants):
    """The value of the variable ``node``, which nothing that :func:`_returned` evaluates can change."""
    if node.value is None:
        raise _NotConstant
    try:
        value, kind = _evaluate_node(node.value, constants)
    except _NotConstant:
        if "&" not in str(node.vtype):
            raise
        value, kind = None, None
    if value is None:
        if "&" not in str(node.vtype):
            raise _NotConstant
        # It names an object without a read of its value.
        kind = _evaluate_node(node.value, constants.types_only())[1]
    if _unqualified(str(node.vtype).replace("&", " ")) != "auto":
        kind = variable_type(node.vtype)
    if kind is None:
        raise _NotConstant
    if value is None or _is_volatile(node.vtype, getattr(node, "qualifiers", None)):
        # A read of it is no constant ([expr.const]), and its type is still known.
        return None, kind
    return int(value != 0) if kind == BOOL else wrapped(value, kind), kind


def _returned(statements, constants):
    """The value the first ``return`` that ``statements`` reach gives, or ``None`` where they reach none."""
    for statement in statements if isinstance(statements, list) else [statements]:
        if isinstance(statement, ReturnNode):
            return _evaluate_node(statement.value, constants)
        if isinstance(statement, VariableNode):
            value = integral_constant_declaration_value(statement, constants)
            if value is None:
                value = _first_value(statement, constants)
            constants.declare(
                statement.name,
                value,
                is_volatile=_is_volatile(
                    statement.vtype, getattr(statement, "qualifiers", None)
                ),
            )
        elif isinstance(statement, BlockNode):
            # Also an ``if`` that declares a variable.
            constants.push()
            value = _returned(statement.statements, constants)
            constants.pop()
            if value is not None:
                return value
        elif isinstance(statement, IfNode) and not statement.if_chain:
            taken = _evaluate_node(statement.condition, constants)[0]
            if taken is None:
                raise _NotConstant
            branch = statement.if_body if taken else statement.else_body
            constants.push()
            value = None if branch is None else _returned(branch, constants)
            constants.pop()
            if value is not None:
                return value
        else:
            raise _NotConstant
    return None


def _evaluate_node(node, constants):
    if isinstance(node, TypedText):
        return _typed_value(node, constants)
    if isinstance(node, str):
        return _TextEvaluator(node, constants).evaluate()
    if isinstance(node, BinaryOpNode):
        if node.op not in _BINARY_PRECEDENCE:
            raise _NotConstant
        left = _evaluate_node(node.left, constants)
        if node.op in ("&&", "||") and left[0] is not None:
            if bool(left[0]) == (node.op == "||"):
                # The other operand is not evaluated.
                return int(bool(left[0])), BOOL
        return binary_result(node.op, left, _evaluate_node(node.right, constants))
    if isinstance(node, UnaryOpNode):
        if node.op not in ("-", "+", "~", "!"):
            raise _NotConstant
        return unary_result(node.op, _evaluate_node(node.operand, constants))
    if isinstance(node, TernaryOpNode):
        condition = _evaluate_node(node.condition, constants)
        if condition[0] is None:
            raise _NotConstant
        taken, other = node.true_expr, node.false_expr
        if not condition[0]:
            taken, other = other, taken
        taken = _evaluate_node(taken, constants)
        try:
            other = _evaluate_node(other, constants.types_only())
        except _NotConstant:
            other = None, None
        return _chosen((1, BOOL), taken, other)
    if isinstance(node, CastNode):
        value, _ = _evaluate_node(node.expression, constants)
        return converted(value, _unqualified(node.target_type))
    if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
        function = getattr(constants, "functions", {}).get(
            node.name.strip().rsplit("::", 1)[-1]
        )
        if function is not None:
            return _call_value(function, node.args or [], constants)
        if len(node.args or []) != 1:
            raise _NotConstant
        if node.name == "sizeof":
            if isinstance(node.args[0], TypedText) or not isinstance(node.args[0], str):
                kind = _evaluate_node(node.args[0], constants.types_only())[1]
                if kind is None:
                    raise _NotConstant
                return kind.size, SIZE
            return _evaluate_node(f"sizeof({node.args[0]})", constants)
        match = _CAST_CALLS.fullmatch(node.name.strip())
        if match is None:
            raise _NotConstant
        value, _ = _evaluate_node(node.args[0], constants)
        return converted(value, match.group("type"))
    raise _NotConstant


def fold_integer_constant(expression, constants):
    """The value and its type (:mod:`.integer_types`) of an integral constant expression (text or CUDA/HIP AST), else ``None``."""
    try:
        folded = _evaluate_node(expression, constants)
    except (_NotConstant, RecursionError):
        return None
    return None if folded[0] is None else folded


def assertion_at_import(name, arguments, constants, refuse):
    """``"true"`` or ``"false"`` where ``name(arguments)`` is a ``static_assert`` whose condition is known here.

    Its condition may name ``constexpr`` locals and call ``constexpr`` functions, which CrossGL has no word for. It has
    none for ``volatile`` either, so ``refuse(reason)`` is called for a condition that reads such a variable.
    """
    if name != "static_assert" or not arguments:
        return None
    try:
        value = _evaluate_node(arguments[0], constants)[0]
    except _VolatileRead as error:
        return refuse(
            f"static_assert reads the volatile variable '{error}', which is not a constant"
        )
    except (_NotConstant, RecursionError):
        return None
    return None if value is None else "true" if value else "false"


def integral_constant_declaration_value(node, constants):
    """The value of ``node`` when it declares a ``const``/``constexpr`` integral constant, else ``None``."""
    value = getattr(node, "value", None)
    if value is None:
        return None
    qualifiers = set(getattr(node, "qualifiers", None) or [])
    vtype = str(getattr(node, "vtype", "") or "")
    if "*" in vtype or "&" in vtype or "[" in vtype or "<" in vtype:
        return None
    words = set(vtype.split()) | qualifiers
    if not {"const", "constexpr"} & words or "volatile" in words:
        return None
    declared = _unqualified(vtype)
    if declared != "auto" and integer_type(declared) is None:
        return None
    folded = fold_integer_constant(value, constants)
    if folded is None or declared == "auto":
        return folded
    known = converted(folded[0], declared)
    return None if known[0] is None else known


def declare_enumerators(constants, node):
    """Record the enumerators of an unscoped enum ``node`` in ``constants``, with their values where they fold.

    An enumerator without an initializer is one more than the one before it, and the first is 0 ([dcl.enum]/2). A
    scoped enum's enumerators need their enum's name, so an extent cannot name them unqualified.
    """
    if getattr(node, "is_scoped", False):
        return
    kind = integer_type(getattr(node, "underlying_type", None) or "")
    known, previous = {}, (-1, kind or INT)
    for member in getattr(node, "members", None) or []:
        if isinstance(member, tuple):
            name, value = member
        else:
            name, value = getattr(member, "name", None), getattr(member, "value", None)
        if value is not None:
            folded = fold_integer_constant(value, constants)
        elif previous is not None:
            folded = previous[0] + 1, previous[1]
        else:
            folded = None
        if folded is not None and kind is None and folded[1] is None:
            folded = None
        if folded is not None and not (kind or folded[1]).holds(folded[0]):
            folded = None
        elif folded is not None and kind is not None:
            folded = folded[0], kind
        constants.declare(name, folded)
        known[name] = previous = folded
    if kind is None:
        # Outside of the enumeration its enumerators promote to the first of these types that holds all of them.
        kinds = [
            kind
            for kind in (INT, UNSIGNED)
            if all(item is not None and kind.holds(item[0]) for item in known.values())
        ]
        for name, folded in known.items():
            if folded is not None:
                constants.declare(name, (folded[0], kinds[0]) if kinds else None)


def extent_identifier(size, prefix):
    """An identifier spelling of an extent CrossGL cannot read (``FFT_storage_size`` for ``FFT::storage_size``).

    It is only the placeholder of a refused extent (``refuse_import``), which lets the importer reach the other
    refusals in the program; no program is written while a refusal is pending.
    """
    replacements = {
        "*": "_mul_",
        "/": "_div_",
        "%": "_mod_",
        "+": "_plus_",
        "-": "_minus_",
    }
    extent = str(size)
    for operator, word in replacements.items():
        extent = extent.replace(operator, word)
    extent = re.sub(r"[^A-Za-z0-9_]+", "_", extent).strip("_")
    extent = re.sub(r"_+", "_", extent) or "expr"
    if extent[0].isdigit():
        extent = f"{prefix}{extent}"
    return extent


# The operators an expression extent keeps: C++ integer arithmetic that every CrossGL target spells the same way.
_EXPRESSION_BINARY_OPERATORS = frozenset(
    {"+", "-", "*", "/", "%", "<<", ">>", "&", "|", "^"}
)
_EXPRESSION_UNARY_OPERATORS = frozenset({"+", "-", "~"})
# The operators of the condition of an extent such as ``n - 1 > 0 ? n - 1 : 1``.
_CONDITION_OPERATORS = frozenset({"<", ">", "<=", ">=", "==", "!=", "&&", "||"})
# C++ words that read like names but make an extent no CrossGL expression can spell.
_NOT_EXTENT_NAMES = frozenset(
    {"sizeof", "alignof", "decltype", "true", "false", "nullptr", "this"}
)


def expression_extent(size, rename=None, declared=None):
    """``(K * 2)`` for an integral extent ``K * 2`` made of names, integer literals and arithmetic, else ``None``.

    A function template's value parameter, such as ``template <int K>`` in ``float s[K * 2]``, has no value where
    the importer reads the template, so the extent cannot fold; CrossGL substitutes the generic value into an
    expression extent (``array<f32, (K * 2)>``) in every declaration, so it is written as the expression. Each name
    is spelled through ``rename`` (the importer's output name for it), and a literal becomes its decimal value with
    ``u`` when the source literal is unsigned. A comparison is kept in the condition of ``c ? a : b``. A qualified
    name, a template-id, ``sizeof``, a call or a truth value has no CrossGL extent spelling, and gives ``None``; so
    does a name for which ``declared`` is false, such as a macro of a header the importer did not read, because no
    target can size the array by it.
    """
    text = str(size).strip()
    pieces = []
    position = 0
    previous = None  # "operand", "open", "close" or "operator"
    # For each open parenthesis, the number of ``?`` still without their ``:``.
    questions = [0]
    has_name = has_condition = compares = False
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            return None
        position = match.end()
        number, name, op = match.group("number"), match.group("name"), match.group("op")
        if number is not None:
            if previous in ("operand", "close"):
                return None
            try:
                value, _ = _literal(number, "")
            except _NotConstant:
                return None
            suffix = "u" if "u" in match.group("suffix").lower() else ""
            pieces.append(f"{value}{suffix}")
            previous = "operand"
        elif name is not None:
            if (
                "::" in name
                or name in _NOT_EXTENT_NAMES
                or previous in ("operand", "close")
            ):
                return None
            if declared is not None and not declared(name):
                return None
            pieces.append(rename(name) if rename is not None else name)
            previous = "operand"
            has_name = True
        elif op == "(":
            if previous in ("operand", "close"):
                return None
            pieces.append("(")
            previous = "open"
            questions.append(0)
        elif op == ")":
            if previous not in ("operand", "close") or len(questions) == 1:
                return None
            if questions.pop():
                return None
            pieces.append(")")
            previous = "close"
        elif previous in ("operand", "close") and op in ("?", ":"):
            questions[-1] += 1 if op == "?" else -1
            if questions[-1] < 0:
                return None
            pieces.append(f" {op} ")
            previous = "operator"
            has_condition = True
        elif previous in ("operand", "close") and op in _CONDITION_OPERATORS:
            pieces.append(f" {op} ")
            previous = "operator"
            compares = True
        elif previous in ("operand", "close") and op in _EXPRESSION_BINARY_OPERATORS:
            pieces.append(f" {op} ")
            previous = "operator"
        elif (
            previous in (None, "open", "operator") and op in _EXPRESSION_UNARY_OPERATORS
        ):
            pieces.append(op)
            previous = "operator"
        else:
            return None
    if questions != [0] or previous not in ("operand", "close") or not has_name:
        return None
    if compares and not has_condition:
        return None
    expression = "".join(pieces)
    if _wrapped_in_parentheses(expression):
        return expression
    return f"({expression})"


def undeclared_extent_names(size, declared):
    """The unqualified names of extent ``size`` for which ``declared`` is false, in source order, without repeats."""
    names = []
    for match in _TOKEN.finditer(str(size)):
        name = match.group("name")
        if (
            name is not None
            and "::" not in name
            and name not in _NOT_EXTENT_NAMES
            and not declared(name)
            and name not in names
        ):
            names.append(name)
    return names


def _wrapped_in_parentheses(expression):
    """Whether the first ``(`` of ``expression`` closes at its last character."""
    if not expression.startswith("("):
        return False
    depth = 0
    for index, char in enumerate(expression):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0:
            return index == len(expression) - 1
    return False


def crossgl_array_extent(size, constants, other_extent):
    """The CrossGL extent for a CUDA or HIP array extent ``size``.

    A constant the importer can evaluate becomes its value, and a bare name or literal it cannot evaluate stays as
    it is. ``other_extent`` spells any other extent: an expression of names (:func:`expression_extent`), or a typed
    import refusal for an extent CrossGL cannot write.
    """
    size = str(size).strip()
    if not size:
        return size
    folded = fold_integer_constant(size, constants)
    if folded is not None and 0 < folded[0] <= _MAX_EXTENT:
        return str(folded[0])
    if re.fullmatch(r"[A-Za-z_]\w*|(?:0[xX][0-9A-Fa-f]+|\d+)[uU]?", size):
        return size
    return other_extent(size)


def size_unsized_array_declaration(node):
    """Give ``T name[] = {...}`` the extent its braced initializer implies, in place.

    An array of unknown bound takes the number of its initializer's elements as its extent ([dcl.init.aggr]/6); the
    importers wrote the type without one (``array<f32>``), which CrossGL reads as a runtime-sized array. Only the
    first extent can be unknown ([dcl.array]/3). A string initializer, and a flat list for an array of arrays (brace
    elision), are left as they are.
    """
    vtype = getattr(node, "vtype", None)
    value = getattr(node, "value", None)
    if not isinstance(vtype, str) or not isinstance(value, InitializerListNode):
        return
    index = vtype.find("[]")
    if index < 0 or "[" in vtype[:index]:
        return
    elements = list(value.elements or [])
    if not elements or any(
        isinstance(element, DesignatedInitializerNode) for element in elements
    ):
        return
    inner = vtype[index + 2 :]
    if inner.strip() and not all(
        isinstance(element, InitializerListNode) for element in elements
    ):
        return
    node.vtype = f"{vtype[:index]}[{len(elements)}]{inner}"
