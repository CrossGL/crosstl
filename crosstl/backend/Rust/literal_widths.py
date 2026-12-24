"""64-bit types of unsuffixed Rust integer literals.

Such a literal takes the type its context asks for (The Rust Reference, "Integer literal expressions"), so in
``let mask: u64 = 1 << 40`` the ``1`` is a ``u64``. A CrossGL literal is a 32-bit integer wherever it stands, and the
shift would lose every bit. The converter therefore gives the literals that such arithmetic starts from the suffix
that Rust infers, and :meth:`RustExpressionMixin.normalize_numeric_literal` writes it as a conversion. A literal
that only meets a 64-bit value, as in ``wide + 1``, converts by itself and keeps its spelling.
"""

from .import_tables import RUST_NUMERIC_LITERAL_RE
from .RustAst import BinaryOpNode, UnaryOpNode

_I32_MAX = 2**31 - 1

_SUFFIXES = {
    "u64": "u64",
    "uint64_t": "u64",
    "i64": "i64",
    "int64_t": "i64",
}
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "&", "|", "^"})
_SHIFTS = frozenset({"<<", ">>"})
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})


def _untyped_integer(value):
    """The number an unsuffixed integer literal writes, or ``None`` for any other expression."""
    if not isinstance(value, str):
        return None
    match = RUST_NUMERIC_LITERAL_RE.match(value.strip())
    if match is None or match.group("suffix"):
        return None
    try:
        return int(match.group("body").replace("_", ""), 0)
    except ValueError:
        # A float, or a decimal number with leading zeros.
        body = match.group("body").replace("_", "")
        return int(body) if body.isdigit() else None


def _typed(value, suffix):
    """``value`` with every literal that its arithmetic starts from written as a ``suffix`` literal."""
    if _untyped_integer(value) is not None:
        return f"{value.strip()}{suffix}"
    if isinstance(value, UnaryOpNode) and value.op in {"-", "!", "~"}:
        value.operand = _typed(value.operand, suffix)
    else:
        _widen_operands(value, suffix)
    return value


def _is_literal(value):
    if isinstance(value, UnaryOpNode) and value.op == "-":
        value = value.operand
    return _untyped_integer(value) is not None


def _widen_operands(value, suffix):
    """Type the literals inside ``value``, arithmetic whose type is the 64-bit ``suffix``."""
    if isinstance(value, UnaryOpNode):
        if value.op in {"!", "~"}:
            value.operand = _typed(value.operand, suffix)
        elif value.op == "-":
            _widen_operands(value.operand, suffix)
    elif isinstance(value, BinaryOpNode):
        if value.op in _SHIFTS:
            value.left = _typed(value.left, suffix)
        elif value.op in _ARITHMETIC:
            if _is_literal(value.left) and _is_literal(value.right):
                value.left = _typed(value.left, suffix)
                return
            value.left = _operand(value.left, suffix)
            value.right = _operand(value.right, suffix)


def _operand(value, suffix):
    """``value`` as an operand beside a 64-bit one: only a number past 32 bits needs a type of its own."""
    number = _untyped_integer(value)
    if number is not None:
        return _typed(value, suffix) if number > _I32_MAX else value
    _widen_operands(value, suffix)
    return value


class RustLiteralWidthMixin:
    """Give unsuffixed literals the 64-bit type of their context."""

    def expect_literal_width(self, value, type_name):
        """Type the literals of the arithmetic ``value``, which stands where a ``type_name`` is expected."""
        suffix = _SUFFIXES.get(type_name)
        if suffix is not None:
            _widen_operands(value, suffix)

    def match_operand_widths(self, node):
        """Type the literals of the operand that stands beside a 64-bit operand in ``node``."""
        if node.op not in _ARITHMETIC and node.op not in _COMPARISONS:
            return
        for side, other in (("left", "right"), ("right", "left")):
            value = getattr(node, side)
            if not isinstance(value, (str, BinaryOpNode, UnaryOpNode)):
                continue
            if not self.is_typed_by_literals(value):
                continue
            suffix = _SUFFIXES.get(self.infer_value_type(getattr(node, other)))
            if suffix is not None:
                setattr(node, side, _operand(value, suffix))
