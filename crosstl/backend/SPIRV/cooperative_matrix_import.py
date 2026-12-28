"""Cooperative matrices (SPV_KHR_cooperative_matrix, SPV_NV_cooperative_matrix) as CrossGL's ``CooperativeMatrix``.

CrossGL spells each operation on such a matrix as a call. Those whose result has a type of its own carry it, as in
``cooperative_matrix_load<CooperativeMatrix<float,8,8,subgroup>>(&memory[0], stride)``. An index into a
matrix selects one of the elements that the invocation holds, ``cooperative_matrix_lane_element(m, i)``.
"""

from __future__ import annotations

from .ray_tracing_import import SpirvInstructionUnsupportedError
from .VulkanAst import (
    ArrayAccessNode,
    FunctionCallNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = [
    "cooperative_matrix_statement",
    "cooperative_matrix_type",
    "cooperative_matrix_value",
    "indexed",
]

_SUBGROUP_SCOPE = 3
_KHR, _NV = "OpTypeCooperativeMatrixKHR", "OpTypeCooperativeMatrixNV"
_OPERANDS = {_KHR: 5, _NV: 4}
_BINARY = {
    "OpFAdd": "add",
    "OpIAdd": "add",
    "OpFSub": "subtract",
    "OpISub": "subtract",
    "OpFMul": "elementwise_multiply",
    "OpIMul": "elementwise_multiply",
    "OpFDiv": "divide",
    "OpSDiv": "divide",
    "OpUDiv": "divide",
}
_NEGATIONS = frozenset({"OpFNegate", "OpSNegate"})
_CONVERSIONS = frozenset(
    {
        "OpFConvert",
        "OpSConvert",
        "OpUConvert",
        "OpConvertFToS",
        "OpConvertFToU",
        "OpConvertSToF",
        "OpConvertUToF",
    }
)
_LOADS = frozenset({"OpCooperativeMatrixLoadKHR", "OpCooperativeMatrixLoadNV"})
_STORES = frozenset({"OpCooperativeMatrixStoreKHR", "OpCooperativeMatrixStoreNV"})
_PRODUCTS = frozenset({"OpCooperativeMatrixMulAddKHR", "OpCooperativeMatrixMulAddNV"})
_LENGTHS = frozenset({"OpCooperativeMatrixLengthKHR", "OpCooperativeMatrixLengthNV"})
# The instructions that move a whole matrix as they move any other value.
_PLAIN = frozenset(
    {
        "OpLoad",
        "OpPhi",
        "OpSelect",
        "OpVariable",
        "OpUndef",
        "OpConstantNull",
        "OpCopyObject",
        "OpFunction",
        "OpFunctionCall",
        "OpFunctionParameter",
        "OpCompositeExtract",
    }
)


_USES = {0: "matrix_a", 1: "matrix_b", 2: "accumulator"}
_INTEGERS = {
    "int": 31,
    "uint": 32,
    "i8": 7,
    "u8": 8,
    "i16": 15,
    "u16": 16,
    "i64": 63,
    "u64": 64,
}


def cooperative_matrix_type(opcode, operands, types, constant_types, integer):
    """Keep the instruction variant and the original ids, and spell the resolved values in CrossGL."""
    if len(operands) != _OPERANDS[opcode]:
        raise SpirvInstructionUnsupportedError(
            opcode,
            f"has {len(operands)} operands instead of {_OPERANDS[opcode]}",
        )
    component = types.get(operands[0], {})
    if component.get("kind") != "scalar" or component["name"] in {"bool", "void"}:
        raise SpirvInstructionUnsupportedError(
            opcode, "requires a scalar numerical component type"
        )

    def constant(index, name):
        operand = operands[index]
        info = types.get(constant_types.get(operand), {})
        allowed = {"int", "uint"} if opcode == _KHR or index == 1 else _INTEGERS
        value = integer(operand)
        if (
            info.get("kind") != "scalar"
            or info.get("name") not in allowed
            or value is None
            or value >= 1 << _INTEGERS[info["name"]]
        ):
            raise SpirvInstructionUnsupportedError(
                opcode, f"requires a constant integer id for {name}, got {operand}"
            )
        return value

    if constant(1, "scope") != _SUBGROUP_SCOPE:
        raise SpirvInstructionUnsupportedError(
            opcode, "of a scope other than the subgroup has no CrossGL form"
        )
    rows, columns = constant(2, "rows"), constant(3, "columns")
    if rows <= 0 or columns <= 0:
        raise SpirvInstructionUnsupportedError(
            opcode, "requires positive rows and columns"
        )
    variant = "KHR" if opcode == _KHR else "NV"
    role = ""
    if opcode == _KHR:
        use = constant(4, "use")
        if use not in _USES:
            raise SpirvInstructionUnsupportedError(opcode, f"has an invalid use {use}")
        role = "," + _USES[use]
    return {
        "kind": "cooperative_matrix",
        "variant": variant,
        "name": (
            f"spirv_{variant.lower()}::CooperativeMatrix<{component['name']},{rows},{columns},subgroup{role}>"
        ),
        "component_type": operands[0],
        "scope": operands[1],
        "rows": operands[2],
        "columns": operands[3],
        "use": operands[4] if opcode == _KHR else None,
    }


def indexed(access, type_info, index):
    """Element ``index`` of ``access``, a value or a variable of the type ``type_info``."""
    if type_info.get("kind") == "cooperative_matrix":
        return FunctionCallNode("cooperative_matrix_lane_element", [access, index])
    return ArrayAccessNode(access, index)


def _call(operation, arguments, result=None):
    name = f"cooperative_matrix_{operation}"
    return FunctionCallNode(f"{name}<{result}>" if result else name, arguments)


def _memory(opcode, pointer, stride, column_major):
    """The arguments that name the memory of a load or a store: ``&memory[first], stride``, and ``0, true`` by column."""
    if not isinstance(pointer, ArrayAccessNode) or stride is None:
        raise SpirvInstructionUnsupportedError(
            opcode, "through a pointer that is not an array's element, or no stride"
        )
    by_column = [VariableNode("", "0"), VariableNode("", "true")]
    return [UnaryOpNode("&", pointer), stride, *(by_column if column_major else [])]


class _Operands:
    """The operands of one instruction, with the lookups of the function it is in."""

    def __init__(self, parser, opcode, operands, state):
        self.parser, self.opcode, self.operands = parser, opcode, operands
        self.state = state

    def value(self, position):
        return self.parser.spirv_assembly_operand_expression(
            self.operands[position],
            self.state["expressions"],
            self.state["names"],
            self.state["decorations"],
            self.state["constants"],
        )

    def type_id(self, position):
        operand = self.operands[position]
        found = self.state["expression_type_ids"].get(operand)
        return found or self.state["constant_types"].get(operand)

    def is_matrix(self, position):
        info = self.state["types"].get(self.type_id(position), {})
        return info.get("kind") == "cooperative_matrix"

    def transfer(self, pointer, matrix_type, first):
        """The memory arguments of a load or a store whose layout and stride start at operand ``first``."""
        self.check_elements(pointer, matrix_type)
        if self.opcode.endswith("KHR"):
            layout = self.parser.spirv_integer_constant_operand(
                self.operands[first], self.state["constants"]
            )
            if layout not in (0, 1):
                raise SpirvInstructionUnsupportedError(
                    self.opcode, "with a layout other than row major and column major"
                )
            stride = self.value(first + 1) if len(self.operands) > first + 1 else None
        else:
            stride = self.value(first)
            column_major = self.state["constants"].get(self.operands[first + 1])
            layout = str(getattr(column_major, "name", column_major)).lower() == "true"
        return _memory(self.opcode, self.value(pointer), stride, layout)

    def check_elements(self, pointer, matrix_type):
        types = self.state["types"]
        _check_variant(self.opcode, types.get(matrix_type, {}))
        pointee = types.get(self.type_id(pointer), {}).get("type_id")
        if types[matrix_type]["component_type"] != pointee:
            raise SpirvInstructionUnsupportedError(
                self.opcode, "in memory whose elements are not those of the matrix"
            )


def _check_variant(opcode, info):
    if info.get("variant") not in {"KHR", "NV"} or not opcode.endswith(info["variant"]):
        raise SpirvInstructionUnsupportedError(
            opcode, "requires the matching cooperative matrix variant"
        )


def cooperative_matrix_value(parser, result_id, opcode, operands, state):
    """The CrossGL expression of an instruction that computes a cooperative matrix, or ``None`` for any other one."""
    if not result_id or not operands:
        return None
    types = state["types"]
    if opcode in _LENGTHS:
        _check_variant(opcode, types.get(operands[1], {}))
        length = parser.spirv_cooperative_matrix_length(
            operands[1], types, state["constants"]
        )
        return VariableNode("", str(length))
    info = types.get(operands[0], {})
    if info.get("kind") != "cooperative_matrix" or opcode in _PLAIN:
        return None
    name = info["name"]
    given = _Operands(parser, opcode, operands, state)
    if opcode in _LOADS:
        return _call("load", given.transfer(1, operands[0], 2), name)
    if opcode in _PRODUCTS:
        _check_variant(opcode, info)
        for position in (1, 2, 3):
            _check_variant(opcode, types.get(given.type_id(position), {}))
        if len(operands) > 4 and str(operands[4]) not in ("None", "0"):
            _check_signs(opcode, operands, types, given)
        return _call("multiply_accumulate", [given.value(n) for n in (1, 2, 3)], name)
    if opcode in _BINARY:
        return _call(_BINARY[opcode], [given.value(1), given.value(2)], name)
    if opcode in _NEGATIONS:
        return _call("negate", [given.value(1)], name)
    if opcode == "OpMatrixTimesScalar":
        return _call("scale", [given.value(1), given.value(2)], name)
    if opcode in _CONVERSIONS and given.is_matrix(1):
        return _call("convert", [given.value(1)], name)
    if opcode == "OpCompositeConstruct" and len(operands) == 2:
        return _call("fill", [given.value(1)], name)
    raise SpirvInstructionUnsupportedError(
        opcode, "on a cooperative matrix has no CrossGL form"
    )


def _check_signs(opcode, operands, types, given):
    """Refuse a product whose operand mask asks for anything but the signedness that the element types have."""
    signed = {
        "MatrixASignedComponentsKHR": given.type_id(1),
        "MatrixBSignedComponentsKHR": given.type_id(2),
        "MatrixCSignedComponentsKHR": given.type_id(3),
        "MatrixResultSignedComponentsKHR": operands[0],
    }
    asked = set(str(operands[4]).split("|"))
    for flag, type_id in signed.items():
        component = types[types[type_id]["component_type"]].get("name", "")
        if (flag in asked) != component.startswith("i"):
            raise SpirvInstructionUnsupportedError(
                opcode, "reads a matrix with another signedness than its type's"
            )
    if asked - set(signed):
        raise SpirvInstructionUnsupportedError(
            opcode, "with a saturating accumulation has no CrossGL form"
        )


def cooperative_matrix_statement(parser, opcode, operands, state):
    """The CrossGL statement of a cooperative matrix store, or ``None`` for any other instruction."""
    if opcode not in _STORES:
        return None
    given = _Operands(parser, opcode, operands, state)
    memory, *layout = given.transfer(0, given.type_id(1), 2)
    return _call("store", [memory, given.value(1), *layout])
