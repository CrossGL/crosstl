"""bfloat16 values in WGSL, which has no such type.

A bfloat16 number is the high half of a binary32 one. The WGSL generator refused the type, because
computing in ``float`` alone changes range and precision. :func:`legalize_bfloat16` keeps every value in a ``float``
that holds a bfloat16 number: the rules are those of :mod:`.half` with one rounding per operation
(``cgl_bfloat_round``, ties to even). Binary32 has more than twice the precision, so rounding its sum, difference,
product, quotient or square root gives the correctly rounded bfloat16 result.

WGSL has no 16-bit storage, so an element of memory takes one 32-bit word, a ``float``. Targets with 16-bit integers
keep the encoding instead (:mod:`.bfloat16_values`).
"""

from __future__ import annotations

import math
import re
import struct

from .. import ast as A
from ..codegen.bfloat_constants import bfloat16_constant_float
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .half import HALF, HalfLegalizer
from .half import widened as widened_half
from .rewrite import call

__all__ = ["Bfloat16UnsupportedError", "bfloat16_type", "legalize_bfloat16"]

_TARGETS = {
    "wgsl": "WGSL has no bfloat16 type (WGSL section 6.2)",
}
_NAME = r"(?:bfloat16_t|bfloat16|bfloat)"
_SCALAR = re.compile(_NAME)
_VECTOR = re.compile(rf"(?:bfloat16vec|{_NAME})([234])|vec([234])<{_NAME}>")
_FIELDS = ("var_type", "param_type", "return_type", "member_type", "const_type")


class Bfloat16UnsupportedError(TranslationDiagnostic):
    """A bfloat16 construct the target cannot compute in binary32."""

    def __init__(self, target, what, *, reason_code, source_location=None):
        self.reason_code = reason_code
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.bfloat16-{reason_code}",)
        super().__init__(
            f"{what}: {_TARGETS[target]}",
            target=target,
            code=f"{CODE_PREFIX}{target}-bfloat16-unsupported",
        )


def _from_name(name):
    name = str(name or "").replace(" ", "")
    if _SCALAR.fullmatch(name):
        return HALF
    match = _VECTOR.fullmatch(name)
    return HALF.with_lanes(int(match.group(1) or match.group(2))) if match else None


def bfloat16_type(node):
    """The bfloat16 value type a type node denotes, through references, as :func:`.half.half_of` gives it."""
    if isinstance(node, str):
        return _from_name(node)
    if isinstance(node, A.PrimitiveType) or (
        isinstance(node, A.NamedType) and not node.generic_args
    ):
        return _from_name(node.name)
    if isinstance(node, A.VectorType):
        element = bfloat16_type(node.element_type)
        if element is not None and str(node.size).isdigit():
            return element.with_lanes(int(node.size))
    if isinstance(node, A.ReferenceType):
        return bfloat16_type(node.referenced_type)
    return None


def _rounded(value):
    """``value`` rounded to bfloat16, or ``None`` when that is not finite."""
    try:
        rounded = bfloat16_constant_float(value)
    except (OverflowError, struct.error):
        return None
    return rounded if math.isfinite(rounded) else None


def _nothing(*_arguments, **_options):
    return None


class _Legalizer(HalfLegalizer):
    """:class:`HalfLegalizer` for bfloat16. A real ``half`` operand makes a binary32 operation."""

    type_of = staticmethod(bfloat16_type)
    type_from_name = staticmethod(_from_name)
    round_value = staticmethod(_rounded)
    FROM_BITS = re.compile(rf"(?:as_type|bitcast)<{_NAME}>")
    TO_BITS = re.compile(
        r"(?:as_type|bitcast)<(?:ushort|short|uint16_t|int16_t|uint16|int16)>|asuint16|asint16"
    )
    TO_VECTOR_BITS = re.compile(
        rf"(?:as_type|bitcast)<(?:{_NAME}[234]|vec[234]<{_NAME}>)>"
    )
    FLOAT_KINDS = {16: "float", 32: "float", 64: "double"}
    # No language has a bfloat16 matrix.
    matrix_shape = column_of = matrix_value = float_matrix_kind = _nothing
    float_matrix_operation = _nothing
    rewrite_matrix_builtin = is_matrix = _refuse_matrices = _nothing

    _OPERATIONS = {
        "cgl_half_div": "/",
        "cgl_half_sqrt": "sqrt",
        "cgl_half_fma": "fma",
        "cgl_half_fmod": "fmod",
    }

    @staticmethod
    def widen(node):
        return widened_half(node, bfloat16_type, _nothing)

    def refuse(self, what, reason_code, node=None):
        raise Bfloat16UnsupportedError(
            self.target,
            what.replace("half", "bfloat16").replace("binary16", "bfloat16"),
            reason_code=reason_code,
            source_location=getattr(node, "source_location", None),
        )

    def helper(self, base, lanes, operands, node, *, mark=True):
        operation = self._OPERATIONS.get(base)
        if operation == "/":
            operands = [A.BinaryOpNode(operands[0], "/", operands[1])]
        elif operation is not None:
            operands = [call(operation, operands)]
        name = (
            "cgl_bfloat_round"
            if operation is not None
            else base.replace("cgl_half_", "cgl_bfloat_")
        )
        return super().helper(name, lanes, operands, node, mark=mark)


def legalize_bfloat16(program, source, target) -> bool:
    """Compute the bfloat16 values of ``program`` in ``float`` for ``target``; whether the target needs it."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return False
    legalizer = _Legalizer(program, str(source or ""), target)
    if not _mentions(program, legalizer):
        return True
    legalizer.run()
    for node in program.walk():
        node.annotations.pop("cgl_half", None)
    for node in program.walk():
        for name, value in list(vars(node).items()):
            if name != "parent" and isinstance(value, A.TypeNode):
                setattr(node, name, _spelled(value, "float"))
    return True


def _mentions(program, legalizer):
    return legalizer._mentions_half() or any(
        _named_in(getattr(node, field, None))
        for node in program.walk()
        for field in _FIELDS
    )


def _named_in(node):
    return isinstance(node, A.TypeNode) and any(
        bfloat16_type(part) is not None
        for part in node.walk()
        if isinstance(part, A.TypeNode)
    )


def _spelled(node, word):
    """``node`` with each bfloat16 type in it replaced by ``word`` (or its vector)."""
    value = bfloat16_type(node) if not isinstance(node, A.ReferenceType) else None
    if value is not None:
        scalar = A.PrimitiveType(word)
        return scalar if value.lanes == 1 else A.VectorType(scalar, value.lanes)
    for field in ("element_type", "pointee_type", "referenced_type"):
        inner = getattr(node, field, None)
        if isinstance(inner, A.TypeNode):
            setattr(node, field, _spelled(inner, word))
    arguments = getattr(node, "generic_args", None)
    if arguments:
        node.generic_args = [
            _spelled(a, word) if isinstance(a, A.TypeNode) else a for a in arguments
        ]
    return node
