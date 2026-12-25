"""bfloat16 values on targets without the type: WGSL and Slang.

A bfloat16 number is the high half of a binary32 one. The generators of these targets refused the type, because
computing in ``float`` alone changes range and precision. :func:`legalize_bfloat16` keeps every value in a ``float``
that holds a bfloat16 number: the rules are those of :mod:`.half` with one rounding per operation
(``cgl_bfloat_round``, ties to even). Binary32 has more than twice the precision, so rounding its sum, difference,
product, quotient or square root gives the correctly rounded bfloat16 result.

In memory the two targets differ, as they do for ``half``:

- WGSL has no 16-bit storage, so an element takes one 32-bit word, a ``float``;
- Slang keeps the 16-bit layout: an element is a ``uint16_t`` with the encoding, converted where the program reads or
  writes it. A bfloat16 vector or structure member in such memory is refused.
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
from .hub_types import call_name, element_type_node, iter_structs
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["Bfloat16UnsupportedError", "bfloat16_type", "legalize_bfloat16"]

_TARGETS = {
    "wgsl": "WGSL has no bfloat16 type (WGSL section 6.2)",
    "slang": "the bfloat16 type of Slang needs an optional device extension",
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
    if target == "slang":
        _refuse_members_in_memory(program, legalizer)
    legalizer.run()
    for node in program.walk():
        node.annotations.pop("cgl_half", None)
    if target == "slang":
        storage = _Storage(program, legalizer)
        storage.run_program()
        legalizer.required = storage.required - legalizer.required
        legalizer.inject()
    word = "uint16_t" if target == "slang" else "float"
    for node in program.walk():
        for name, value in list(vars(node).items()):
            if name != "parent" and isinstance(value, A.TypeNode):
                setattr(node, name, _spelled(value, word))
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


# Slang memory -------------------------------------------------------------------------------------------------
def _refuse_members_in_memory(program, legalizer):
    """Refuse bfloat16 members of structures that buffers or constant memory hold."""
    structs = {node.name: node for node in iter_structs(program)}
    pending = [
        element_type_node(getattr(node, field, None))
        or getattr(getattr(node, field, None), "referenced_type", None)
        for node in program.walk()
        for field in _FIELDS
        if getattr(node, field, None) is not None
        and legalizer.widen(getattr(node, field)) is None
    ]
    pending += [
        member.member_type
        for block in getattr(program, "cbuffers", None) or []
        for member in getattr(block, "members", None) or []
    ]
    seen = set()
    while pending:
        node = pending.pop()
        while isinstance(node, A.ArrayType):
            node = node.element_type
        name = str(getattr(node, "name", None))
        if name in seen or name not in structs:
            continue
        seen.add(name)
        for member in structs[name].members or []:
            if _named_in(member.member_type):
                legalizer.refuse(
                    f"the bfloat16 member '{member.name}' of '{name}' in a buffer",
                    "member-storage",
                    member,
                )
            pending.append(member.member_type)


def _is_written(parameter):
    return bool(set(getattr(parameter, "qualifiers", None) or []) & {"out", "inout"})


class _Storage(ScopedWalker):
    """Converts between the ``float`` of a bfloat16 value and its 16-bit encoding where the program meets memory.

    It runs once every declaration outside memory is a ``float``, so an expression still declared bfloat16 is an
    element of memory.
    """

    def __init__(self, program, legalizer):
        super().__init__(program)
        self.legalizer = legalizer
        self.required = set()
        # The calls that write elements through ``out`` or ``inout`` parameters, and the statements they become.
        self.writers = {}
        self.statements = {}

    def run_program(self):
        super().run_program()
        for node in self.writers.values():
            self.legalizer.refuse(
                "a bfloat16 element written by a call used as a value",
                "element-argument",
                node,
            )

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode) and self._is_element(node.initial_value):
            set_child(node, "initial_value", None, self._read(node.initial_value))

    def visit(self, node):
        if isinstance(node, A.ExpressionStatementNode):
            writer = self.writers.pop(id(node.expression), None)
            if writer is not None:
                self.statements[id(node)] = self._with_copies(node)
        kept = self._kept_operands(node)
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if id(child) in self.statements:
                set_child(node, field, key, self.statements.pop(id(child)))
                continue
            if any(child is other for other in kept) or not self._is_element(child):
                continue
            set_child(node, field, key, self._read(child))
        if isinstance(node, A.AssignmentNode) and self._is_element(node.target):
            set_child(node, "value", None, self._encoded(node.value))
        elif isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_store":
            element = bfloat16_type(self._buffer_element(node.arguments[0]))
            if element is not None:
                node.arguments[2] = self._encoded(node.arguments[2])
                node.args = node.arguments

    def _kept_operands(self, node):
        """The children of ``node`` that name an element rather than read it."""
        if isinstance(node, A.AssignmentNode):
            return [node.target]
        if isinstance(node, A.UnaryOpNode) and node.op == "&":
            return [node.operand]
        if isinstance(node, A.FunctionCallNode):
            callees = self.legalizer.functions.get(call_name(node)) or []
            parameters = callees[0].parameters or [] if len(callees) == 1 else []
            pairs = list(zip(node.arguments or [], parameters))
            written = [a for a, p in pairs if _is_written(p) and self._is_element(a)]
            if written:
                self.writers[id(node)] = node
            return written + [
                argument
                for argument, parameter in pairs
                if isinstance(parameter_type(parameter), A.ReferenceType)
            ]
        return []

    def _with_copies(self, statement):
        """A block that calls with a ``float`` copy of each element the call writes, and writes the copies back."""
        node = statement.expression
        copies, writes = [], []
        parameters = self.legalizer.functions[call_name(node)][0].parameters
        for index, parameter in enumerate(parameters):
            element = node.arguments[index]
            if not _is_written(parameter) or not self._is_element(element):
                continue
            if not is_pure(element):
                self.legalizer.refuse(
                    "a bfloat16 argument with side effects", "impure-lvalue", node
                )
            name = f"cgl_bfloat_copy{index}"
            copies.append(
                A.VariableNode(
                    name, A.PrimitiveType("float"), self._read(clone(element))
                )
            )
            copy = A.IdentifierNode(name)
            writes.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(element, self._encoded(copy))
                )
            )
            node.arguments[index] = clone(copy)
        node.args = node.arguments
        return A.BlockNode([*copies, statement, *writes])

    def _is_element(self, node):
        if isinstance(node, A.FunctionCallNode):
            element = (
                self._buffer_element(node.arguments[0])
                if call_name(node) == "buffer_load" and node.arguments
                else None
            )
        elif isinstance(node, A.UnaryOpNode) and node.op == "*":
            element = element_type_node(self.scope.node_type(node.operand))
        else:
            element = self.scope.node_type(node)
        value = bfloat16_type(element)
        if value is not None and value.lanes > 1:
            self.legalizer.refuse("a bfloat16 vector in memory", "vector-storage", node)
        return value is not None

    def _buffer_element(self, buffer):
        declared = self.scope.node_type(buffer)
        return element_type_node(declared) if declared is not None else None

    def _read(self, node):
        self.required.add(("cgl_bfloat_from_bits", 1))
        return call("cgl_bfloat_from_bits", [call("uint", [node])])

    def _encoded(self, value):
        self.required.add(("cgl_bfloat_to_bits", 1))
        return call("uint16_t", [call("cgl_bfloat_to_bits", [value])])
