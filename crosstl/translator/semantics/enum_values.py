"""CrossGL enum values where a target needs an integer: array extents and conversions to an enum type.

Every generator declares a CrossGL enumerator ``E::A`` as an integer constant of its own (``E_A``) and an enum-typed
variable as its underlying integer type, but these uses of an enum still reached the targets as written:

* an array extent that names an enumerator, ``float weights[Mode::Count]``, which HLSL and GLSL emitted verbatim and
  SPIR-V could not size;
* an enumerator computed from others, ``Large = Small << 2``: GLSL counted on from 0 behind it, and SPIR-V took the
  number behind the previous one instead;
* a conversion to the enum type, ``Mode(value)`` (C++ functional cast), which HLSL and Metal emitted as a call to an
  undeclared function.

:func:`lower_enum_values` folds each such enumerator and extent to its integer, following C's rules (an enumerator without an
initializer is one more than the previous one, C++17 section 10.2), and rewrites each conversion to a conversion to
the underlying type (``int`` unless the enum names one). An extent whose value cannot be computed keeps its spelling.

The generators give every enum the size of ``int``. ``enum class Kind : unsigned char`` takes one byte, so a buffer of
a structure that holds it has other offsets. Such an enum becomes its underlying type everywhere, and its enumerators
numbers of that type (:mod:`.sized_enums`).
"""

from __future__ import annotations

from .. import ast as A
from .constant_calls import program_evaluators
from .hub_types import INT32, call_name, type_from_node
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker
from .sized_enums import lower_sized_enums

__all__ = [
    "enum_values",
    "enumerator_names",
    "integer_value",
    "lower_enum_values",
    "scalar_enum_names",
    "scalar_enums",
]

_CARRYING = frozenset({"cgl", "crossgl", ""})
# Their generators compute an enumerator without the names of others, or count on from 0 behind one.
_UNNAMED = frozenset(
    {"opengl", "glsl", "gles", "essl", "webgl", "vulkan", "spirv", "spir-v"}
)
_OPERATORS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "<<": lambda a, b: a << b if 0 <= b < 64 else None,
    ">>": lambda a, b: a >> b if 0 <= b < 64 else None,
    "/": lambda a, b: int(a / b) if b and abs(a) < 2**52 else None,
    "%": lambda a, b: a - b * int(a / b) if b and abs(a) < 2**52 else None,
    "^": lambda a, b: a ^ b,
    "|": lambda a, b: a | b,
    "&": lambda a, b: a & b,
}
_SIGNS = {"-": lambda a: -a, "+": lambda a: a, "~": lambda a: ~a}


def _enums(program):
    return [
        node
        for node in getattr(program, "structs", None) or []
        if isinstance(node, A.EnumNode)
    ]


def integer_value(node, values):
    """The integer ``node`` denotes, or ``None``: literals, enumerators in ``values`` and operators between them."""
    if isinstance(node, A.LiteralNode):
        text = str(node.value).rstrip("uUlL")
        try:
            return int(text, 0)
        except ValueError:
            return None
    if isinstance(node, A.IdentifierNode):
        return values.get(node.name)
    if isinstance(node, A.BinaryOpNode):
        operation = _OPERATORS.get(getattr(node, "operator", getattr(node, "op", None)))
        left = integer_value(getattr(node, "left", None), values)
        right = integer_value(getattr(node, "right", None), values)
        if operation is None or left is None or right is None:
            return None
        return operation(left, right)
    if isinstance(node, A.UnaryOpNode):
        operator = getattr(node, "operator", getattr(node, "op", None))
        operand = integer_value(getattr(node, "operand", None), values)
        if operand is not None and operator in _SIGNS:
            return _SIGNS[operator](operand)
    return None


class _Initializers:
    """The values of enumerators' initializers. One evaluator reads the program's constants and functions."""

    def __init__(self, program):
        self.program = program
        self.evaluator = None
        self.known = []

    def define(self, enum, variant, value):
        """Let later initializers name ``variant``; those of its own enum name it unqualified."""
        hub = type_from_node(enum.underlying_type) if enum.underlying_type else INT32
        if hub is not None and hub.kind in "iu" and hub.lanes == 1:
            names = (f"{enum.name}::{variant.name}", variant.name)
            self.known.append((names, value, hub))
            if self.evaluator is not None:
                self.evaluator.define_enumerator(names, value, hub)

    def value(self, initializer, values):
        """The integer of ``initializer``, or ``None``: ``int(Kind::Count) * kLanes + 1`` too, and ``twice(4)``."""
        value = integer_value(initializer, values)
        if value is not None:
            return value
        if self.evaluator is None:
            _scope, self.evaluator = next(program_evaluators(self.program))
            for entry in self.known:
                self.evaluator.define_enumerator(*entry)
        value = self.evaluator.value(initializer)
        return int(value) if isinstance(value, int) else None


def enum_values(program) -> dict:
    """``{"E::A": value}`` for every enumerator whose value is a constant integer expression."""
    values = {}
    initializers = _Initializers(program)
    for enum in _enums(program):
        next_value, own = 0, {}
        for variant in getattr(enum, "variants", None) or []:
            value = next_value
            if getattr(variant, "value", None) is not None:
                # An initializer may also name an earlier enumerator of its own enum unqualified.
                value = initializers.value(variant.value, {**values, **own})
            if value is None:
                next_value = None
                continue
            values[f"{enum.name}::{variant.name}"] = own[variant.name] = value
            values.setdefault(variant.name, value)
            initializers.define(enum, variant, value)
            next_value = value + 1
    return values


def _is_scalar_enum(enum):
    """Whether ``enum`` has no payload variants, so each of its values is an integer."""
    return not any(
        getattr(variant, "fields", None) or getattr(variant, "data", None)
        for variant in getattr(enum, "variants", None) or []
    )


def scalar_enums(program) -> list:
    """The program's named enums without payload variants: their values are integers, not aggregates."""
    return [enum for enum in _enums(program) if enum.name and _is_scalar_enum(enum)]


def scalar_enum_names(program) -> frozenset:
    """The names of :func:`scalar_enums`."""
    return frozenset(enum.name for enum in scalar_enums(program))


def enumerator_names(program) -> frozenset:
    """``E::A`` for every enumerator of an enum without payloads; each is a constant expression (C++17 10.2)."""
    return frozenset(
        f"{enum.name}::{variant.name}"
        for enum in _enums(program)
        if enum.name and _is_scalar_enum(enum)
        for variant in getattr(enum, "variants", None) or []
        if getattr(variant, "name", None)
    )


def _underlying(enum):
    underlying = getattr(enum, "underlying_type", None)
    name = getattr(underlying, "name", underlying)
    return str(name) if name else "int"


class _ArithmeticEnums(ScopedWalker):
    """Rust cannot apply a numeric operator to a fieldless enumeration."""

    def __init__(self, program, enums):
        super().__init__(program)
        self.enums = enums
        self.numeric = set()
        self.choices = {}

    def _enum(self, node):
        if isinstance(node, A.IdentifierNode) and "::" in node.name:
            name = node.name.rsplit("::", 1)[0]
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name not in self.enums:
                name = getattr(self.scope.functions.get(name), "name", None)
        elif isinstance(node, A.TernaryOpNode):
            return self.choices.get(id(node))
        else:
            name = getattr(self.scope.node_type(node), "name", None)
        return name if name in self.enums else None

    def visit(self, node):
        if isinstance(node, A.UnaryOpNode) and node.op in _SIGNS:
            operands = [node.operand]
        elif isinstance(node, A.BinaryOpNode) and node.op in _OPERATORS:
            operands = [node.left, node.right]
        elif isinstance(node, A.TernaryOpNode):
            left, right = self._enum(node.true_expr), self._enum(node.false_expr)
            if left == right:
                self.choices[id(node)] = left
            else:
                self.numeric.update(name for name in (left, right) if name)
            return
        else:
            return
        self.numeric.update(name for op in operands if (name := self._enum(op)))


def lower_enum_values(program, target, *, source="") -> int:
    """Fold enumerator array extents and rewrite conversions to enum types for ``target``; returns the count."""
    if str(target or "").lower() in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    enums = {enum.name: enum for enum in _enums(program) if enum.name}
    if not enums:
        return 0
    for enum in enums.values():
        for variant in enum.variants:
            value = getattr(variant.value, "value", None)
            if isinstance(value, bool):
                # ``enum Flag : bool { Off = false }``: the constants are integers.
                variant.value = A.LiteralNode(int(value), A.PrimitiveType("int"))
    values = enum_values(program)
    always = str(target or "").lower() in _UNNAMED
    changed = 0
    numeric = set()
    if target == "rust" and source not in {"metal", "rust"}:
        arithmetic = _ArithmeticEnums(program, enums)
        arithmetic.run_program()
        numeric = arithmetic.numeric
    for enum in lower_sized_enums(
        program, enums.values(), values, target, source=source, numeric_uses=numeric
    ):
        del enums[enum.name]
        changed += 1
    changed += sum(_fold_enumerators(enum, values, always) for enum in enums.values())

    def visit(node):
        nonlocal changed
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            visit(child)
            if isinstance(child, A.FunctionCallNode):
                function = getattr(child, "function", None)
                name = function.name if isinstance(function, A.IdentifierNode) else None
                arguments = list(getattr(child, "arguments", None) or [])
                if name in enums and len(arguments) == 1:
                    set_child(
                        node,
                        field,
                        key,
                        A.FunctionCallNode(
                            A.IdentifierNode(_underlying(enums[name])), arguments
                        ),
                    )
                    changed += 1
        for type_field in ("var_type", "vtype", "param_type", "member_type"):
            changed += _fold_extent(getattr(node, type_field, None), values)

    visit(program)
    return changed


def _is_signed_literal(node):
    if isinstance(node, A.UnaryOpNode):
        node = node.operand
    return isinstance(node, A.LiteralNode)


def _fold_enumerators(enum, values, always) -> int:
    """Give each enumerator that is computed from others, ``B = A << 2``, its value, for a target that may not see ``A``."""
    changed = 0
    for previous, variant in zip([None, *enum.variants], enum.variants):
        value = values.get(f"{enum.name}::{variant.name}")
        if variant.value is None and value is None and previous is not None:
            # One more than an enumerator that only the target can compute, from a specialization constant.
            behind = A.IdentifierNode(f"{enum.name}::{previous.name}")
            variant.value = A.BinaryOpNode(
                behind, "+", A.LiteralNode(1, A.PrimitiveType("int"))
            )
            changed += 1
            continue
        if variant.value is None or value is None or _is_signed_literal(variant.value):
            continue
        if not always and all(
            "::" in node.name
            for node in (variant.value, *variant.value.walk())
            if isinstance(node, A.IdentifierNode)
        ):
            continue
        literal = A.LiteralNode(abs(value), A.PrimitiveType("int"))
        variant.value = A.UnaryOpNode("-", literal) if value < 0 else literal
        changed += 1
    return changed


def _fold_extent(type_node, values) -> int:
    changed = 0
    while isinstance(type_node, A.ArrayType):
        size = getattr(type_node, "size", None)
        value = integer_value(size, values) if isinstance(size, A.ASTNode) else None
        if value is not None and not isinstance(size, A.LiteralNode):
            type_node.size = A.LiteralNode(value, A.PrimitiveType("int"))
            changed += 1
        type_node = getattr(type_node, "element_type", None)
    return changed
