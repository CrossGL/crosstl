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

import re
from contextlib import contextmanager

from ..common_ast import (
    BinaryOpNode,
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

__all__ = [
    "IntegerConstants",
    "crossgl_array_extent",
    "declare_enumerators",
    "expression_extent",
    "extent_identifier",
    "fold_integer_constant",
    "holds_at_import",
    "integral_constant_declaration_value",
    "size_unsized_array_declaration",
    "undeclared_extent_names",
]

_INTEGRAL_WORDS = frozenset(
    {
        "char",
        "short",
        "int",
        "long",
        "signed",
        "unsigned",
        "size_t",
        "ptrdiff_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "uint",
        "auto",
    }
)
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
    r"|unsigned|size_t|u?int(?:8|16|32|64)_t)(?:\s*>)?"
)
# The largest extent folded: a 32-bit signed int, the widest array index every target takes.
_MAX_EXTENT = 2**31 - 1
_MAX_UNSIGNED = 2**32 - 1
_NARROW_BITS = {
    **dict.fromkeys(("char", "int8_t", "uint8_t"), 8),
    **dict.fromkeys(("short", "int16_t", "uint16_t"), 16),
}


class IntegerConstants:
    """The integral constants in scope where the importer is, by name; ``None`` marks a name that is not one."""

    def __init__(self, functions=()):
        self.scopes = [{}]
        # The ``constexpr`` functions of the program by their unqualified name, ``None`` for an overloaded one.
        self.functions = {}
        for function in functions or ():
            if "constexpr" in (getattr(function, "qualifiers", None) or ()):
                name = str(getattr(function, "name", "")).rsplit("::", 1)[-1]
                self.functions[name] = None if name in self.functions else function

    def new_scope(self):
        """Start a function or class scope that sees the program declarations but no caller locals."""
        inner = IntegerConstants()
        inner.functions = self.functions
        inner.scopes = [self.scopes[0], {}]
        return inner

    def push(self):
        self.scopes.append({})

    def pop(self):
        if len(self.scopes) > 1:
            self.scopes.pop()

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

    def declare(self, name, value=None):
        """Record ``name`` in the innermost scope: an ``(int, unsigned)`` value, or ``None`` when it hides one."""
        if isinstance(name, str) and name:
            self.scopes[-1][name] = value

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def declares(self, name):
        """Whether a declaration of ``name`` (a constant, variable, parameter or enumerator) is in scope."""
        return any(name in scope for scope in self.scopes)


class _NotConstant(Exception):
    pass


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
    return value, "u" in suffix.lower() or value > _MAX_EXTENT


def _binary(op, left, right):
    (a, a_unsigned), (b, b_unsigned) = left, right
    unsigned = a_unsigned or b_unsigned
    if op in ("<<", ">>"):
        if b < 0 or b >= 64:
            raise _NotConstant
        unsigned = a_unsigned
        value = a << b if op == "<<" else a >> b
    elif op in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
        if unsigned and (a < 0 or b < 0) and op not in ("&&", "||"):
            # The usual arithmetic conversions would wrap the negative operand first.
            raise _NotConstant
        value = int(
            {
                "==": a == b,
                "!=": a != b,
                "<": a < b,
                ">": a > b,
                "<=": a <= b,
                ">=": a >= b,
                "&&": bool(a) and bool(b),
                "||": bool(a) or bool(b),
            }[op]
        )
        return value, False
    elif op in ("/", "%"):
        if b == 0:
            raise _NotConstant
        quotient = abs(a) // abs(b)
        if (a < 0) != (b < 0):
            quotient = -quotient
        value = quotient if op == "/" else a - quotient * b
    else:
        value = {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "&": lambda: a & b,
            "|": lambda: a | b,
            "^": lambda: a ^ b,
        }[op]()
    if (
        not (0 if unsigned else -_MAX_EXTENT - 1)
        <= value
        <= (_MAX_UNSIGNED if unsigned else _MAX_EXTENT)
    ):
        # Whether this wraps depends on the width of the operands, which is not kept.
        raise _NotConstant
    return value, unsigned


def _unary(op, operand):
    value, unsigned = operand
    if op == "+":
        return value, unsigned
    if op == "!":
        return int(not value), False
    if unsigned:
        raise _NotConstant
    return (-value if op == "-" else ~value), False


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
        false_value = self.conditional()
        return true_value if condition[0] else false_value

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
            left = _binary(op, left, right)

    def unary(self):
        token = self.peek()
        if token is not None and token.group("op") in ("-", "+", "~", "!"):
            self.index += 1
            return _unary(token.group("op"), self.unary())
        return self.primary()

    def size_of_type(self):
        """The bytes of the fundamental type in ``sizeof(unsigned int)``."""
        words = []
        if not self.take_op("("):
            raise _NotConstant
        while not self.take_op(")"):
            token = self.peek()
            if token is None or token.group("name") is None:
                raise _NotConstant
            words.append(token.group("name"))
            self.index += 1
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
            return int(name == "true"), False
        if name == "sizeof":
            return self.size_of_type(), True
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
        value = self.constants.lookup(name) if self.constants is not None else None
        if value is None:
            raise _NotConstant
        return value


def _converted(value, type_text):
    """The ``(value, unsigned)`` of ``value`` converted to an integral type ([conv.integral], [conv.bool])."""
    words = set(str(type_text).split()) - _DECLARATION_QUALIFIERS
    if words == {"bool"}:
        return int(bool(value)), False
    if not words or not words <= _INTEGRAL_WORDS - {"auto"}:
        raise _NotConstant
    unsigned = bool(words & _UNSIGNED_WORDS)
    bits = next((_NARROW_BITS[word] for word in words if word in _NARROW_BITS), None)
    if bits is not None:
        value %= 1 << bits
        if not unsigned and value >> (bits - 1):
            if words == {"char"}:
                # Whether it has a sign depends on the host.
                raise _NotConstant
            value -= 1 << bits
        return value, unsigned
    if (
        not (0 if unsigned else -_MAX_EXTENT - 1)
        <= value
        <= (_MAX_UNSIGNED if unsigned else _MAX_EXTENT)
    ):
        raise _NotConstant
    return value, unsigned


def _call_value(function, arguments, constants):
    """The value a ``constexpr`` function returns for constant ``arguments``, nodes or values ([dcl.constexpr]).

    Its body may declare constants, test them with ``if`` and return. Anything else is not evaluated.
    """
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
        inner.declare(parameter.name, _converted(value, parameter.vtype))
    result = _returned(function.body, inner)
    if result is None:
        raise _NotConstant
    return _converted(result[0], function.return_type)


def _returned(statements, constants):
    """The value the first ``return`` that ``statements`` reach gives, or ``None`` where they reach none."""
    for statement in statements if isinstance(statements, list) else [statements]:
        if isinstance(statement, ReturnNode):
            return _evaluate_node(statement.value, constants)
        if isinstance(statement, VariableNode):
            value = integral_constant_declaration_value(statement, constants)
            if value is None:
                raise _NotConstant
            constants.declare(statement.name, value)
        elif isinstance(statement, IfNode) and not statement.if_chain:
            taken = _evaluate_node(statement.condition, constants)[0]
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
    if isinstance(node, str):
        return _TextEvaluator(node, constants).evaluate()
    if isinstance(node, BinaryOpNode):
        if node.op not in _BINARY_PRECEDENCE:
            raise _NotConstant
        return _binary(
            node.op,
            _evaluate_node(node.left, constants),
            _evaluate_node(node.right, constants),
        )
    if isinstance(node, UnaryOpNode):
        if node.op not in ("-", "+", "~", "!"):
            raise _NotConstant
        return _unary(node.op, _evaluate_node(node.operand, constants))
    if isinstance(node, TernaryOpNode):
        condition = _evaluate_node(node.condition, constants)
        branch = node.true_expr if condition[0] else node.false_expr
        return _evaluate_node(branch, constants)
    if isinstance(node, CastNode):
        value, _ = _evaluate_node(node.expression, constants)
        return _converted(value, node.target_type)
    if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
        function = getattr(constants, "functions", {}).get(
            node.name.strip().rsplit("::", 1)[-1]
        )
        if function is not None:
            return _call_value(function, node.args or [], constants)
        if len(node.args or []) != 1:
            raise _NotConstant
        match = _CAST_CALLS.fullmatch(node.name.strip())
        if match is None:
            raise _NotConstant
        value, _ = _evaluate_node(node.args[0], constants)
        return _converted(value, match.group("type"))
    raise _NotConstant


def fold_integer_constant(expression, constants):
    """The ``(value, unsigned)`` of an integral constant expression (text or CUDA/HIP AST), else ``None``."""
    try:
        return _evaluate_node(expression, constants)
    except (_NotConstant, RecursionError):
        return None


def holds_at_import(name, arguments, constants):
    """Whether ``name(arguments)`` is a ``static_assert`` whose condition is known to be true here.

    Its condition may name ``constexpr`` locals and call ``constexpr`` functions, which CrossGL has no word for.
    """
    if name != "static_assert" or not arguments:
        return False
    folded = fold_integer_constant(arguments[0], constants)
    return folded is not None and folded[0] != 0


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
    type_words = set(vtype.split()) - _DECLARATION_QUALIFIERS
    if not type_words or not type_words <= _INTEGRAL_WORDS | {"bool"}:
        return None
    folded = fold_integer_constant(value, constants)
    if folded is None:
        return None
    if type_words == {"auto"}:
        return folded
    try:
        return _converted(folded[0], " ".join(type_words))
    except _NotConstant:
        return None


def declare_enumerators(constants, node):
    """Record the enumerators of an unscoped enum ``node`` in ``constants``, with their values where they fold.

    An enumerator without an initializer is one more than the one before it, and the first is 0 ([dcl.enum]/2). A
    scoped enum's enumerators need their enum's name, so an extent cannot name them unqualified.
    """
    if getattr(node, "is_scoped", False):
        return
    unsigned = "unsigned" in str(getattr(node, "underlying_type", None) or "")
    previous = (-1, unsigned)
    for member in getattr(node, "members", None) or []:
        if isinstance(member, tuple):
            name, value = member
        else:
            name, value = getattr(member, "name", None), getattr(member, "value", None)
        if value is not None:
            folded = fold_integer_constant(value, constants)
        elif previous is not None:
            folded = (previous[0] + 1, previous[1])
        else:
            folded = None
        if folded is not None:
            folded = (folded[0], unsigned)
            if unsigned and folded[0] < 0:
                folded = None
        constants.declare(name, folded)
        previous = folded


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
