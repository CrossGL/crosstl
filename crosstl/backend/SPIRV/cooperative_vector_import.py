"""Cooperative vectors (SPV_NV_cooperative_vector) as CrossGL's ``CoopVec``.

SPV_EXT_long_vector gave the instruction that declares the type a second name, ``OpTypeVectorIdEXT``. CrossGL's vectors have the operators and the functions of the
elements that SPIR-V has instructions for; only their memory, their products and their conversions are calls::

    %y = OpCooperativeVectorMatrixMulNV %v3 %x %type %matrix ...    coopVecMatMulPacked<float, 3>(x, ..., &matrix[0], ...)
"""

from __future__ import annotations

from crosstl.translator.cooperative_vector_names import component_type, matrix_layout

from .cooperative_matrix_import import (
    _CONVERSIONS,
    _Operands,
    cooperative_matrix_statement,
    cooperative_matrix_value,
)
from .ray_tracing_import import SpirvInstructionUnsupportedError
from .VulkanAst import ArrayAccessNode, FunctionCallNode, UnaryOpNode, VariableNode

__all__ = [
    "VECTOR_TYPES",
    "cooperative_statement",
    "cooperative_value",
    "cooperative_vector_type",
]

VECTOR_TYPES = frozenset({"OpTypeVectorIdEXT", "OpTypeCooperativeVectorNV"})
_LOAD = "OpCooperativeVectorLoadNV"
_PRODUCTS = {
    "OpCooperativeVectorMatrixMulNV": (6, "coopVecMatMulPacked"),
    "OpCooperativeVectorMatrixMulAddNV": (9, "coopVecMatMulAddPacked"),
}
_SIGNED = {"MatrixASignedComponentsKHR": 1, "MatrixResultSignedComponentsKHR": 0}
_IGNORED = frozenset({"MatrixBSignedComponentsKHR", "MatrixCSignedComponentsKHR"})


def cooperative_vector_type(opcode, component, count, operands):
    """The description of a vector type of ``count`` elements, the type whose CrossGL name is ``component``."""
    if component is None or not count:
        raise SpirvInstructionUnsupportedError(
            opcode, "whose length a specialization constant gives has no CrossGL form"
        )
    return {
        "kind": "cooperative_vector",
        "name": f"CoopVec<{component}, {count}>",
        "component_type": operands[0],
        "element_type": operands[0],
        "component_count": str(count),
    }


class _VectorOperands(_Operands):
    """The operands of an instruction, with those that name a buffer or a constant of the extension."""

    def refuse(self, reason):
        raise SpirvInstructionUnsupportedError(self.opcode, reason)

    def buffer(self, position):
        """The address of the first element of the array that operand ``position`` points to."""
        types = self.state["types"]
        pointee = types.get(self.type_id(position), {}).get("type_id")
        if types.get(pointee, {}).get("kind") not in ("array", "runtime_array"):
            self.refuse("through a pointer that is not an array has no CrossGL form")
        zero = VariableNode("", "0")
        return UnaryOpNode("&", ArrayAccessNode(self.value(position), zero))

    def number(self, position):
        value = self.parser.spirv_integer_constant_operand(
            self.operands[position], self.state["constants"]
        )
        if value is None:
            self.refuse("with a shape that is not a known constant")
        return value

    def named(self, position, names):
        name = names(self.number(position))
        if name is None:
            self.refuse(f"with the unknown constant {self.number(position)}")
        return VariableNode("", name)

    def stride(self, position):
        given = len(self.operands) > position
        return self.value(position) if given else VariableNode("", "0")

    def product(self, info):
        first, function = _PRODUCTS[self.opcode]
        transposed = self.state["constants"].get(self.operands[first + 3])
        transposed = str(getattr(transposed, "name", transposed)).lower()
        if transposed not in ("true", "false"):
            self.refuse("with a transposition that is not a known constant")
        rows, columns = self.number(first), self.number(first + 1)
        if str(rows) != info["component_count"]:
            self.refuse("of a matrix whose rows are not as many as the result's values")
        self.check_signs(first + 5)
        given = [
            self.value(1),
            self.named(2, component_type),
            VariableNode("", str(columns)),
        ]
        for buffer in range(3, first, 3):
            given += [
                self.buffer(buffer),
                self.value(buffer + 1),
                self.named(buffer + 2, component_type),
            ]
        given += [
            self.named(first + 2, matrix_layout),
            VariableNode("", transposed),
            self.stride(first + 4),
        ]
        return FunctionCallNode(f"{function}{_arguments(info)}", given)

    def check_signs(self, position):
        """Refuse an operand mask that gives the input or the result another signedness than its type has."""
        mask = self.operands[position] if len(self.operands) > position else "None"
        asked = set(str(mask).split("|")) - {"None", "0"}
        types = self.state["types"]
        for flag in asked - _IGNORED:
            if flag not in _SIGNED:
                self.refuse(f"with the operand '{flag}' has no CrossGL form")
            type_id = self.type_id(1) if _SIGNED[flag] else self.operands[0]
            component = types[types[type_id]["component_type"]].get("name", "")
            if not component.startswith("i"):
                self.refuse("reads a vector with another signedness than its type's")


def _arguments(info):
    """``<float, 4>`` of the vector type ``info``."""
    return info["name"][len("CoopVec") :]


def cooperative_value(parser, result_id, opcode, operands, state):
    """The CrossGL expression of an instruction that only cooperative matrices or vectors need, or ``None``."""
    info = state["types"].get(operands[0], {}) if result_id and operands else {}
    if info.get("kind") != "cooperative_vector":
        return cooperative_matrix_value(parser, result_id, opcode, operands, state)
    given = _VectorOperands(parser, opcode, operands, state)
    if opcode == _LOAD:
        element, _, count = _arguments(info)[1:-1].partition(", ")
        return FunctionCallNode(
            f"coopVecLoad<{count}, {element}>", [given.buffer(1), given.value(2)]
        )
    if opcode in _PRODUCTS:
        return given.product(info)
    if opcode in _CONVERSIONS:
        return FunctionCallNode(info["name"], [given.value(1)])
    if opcode == "OpCompositeConstruct":
        values = [given.value(position) for position in range(1, len(operands))]
        if str(len(values)) != info["component_count"]:
            given.refuse("makes a vector of other vectors, which has no CrossGL form")
        same = len(set(operands[1:])) == 1
        return FunctionCallNode(info["name"], values[:1] if same else values)
    return None


def cooperative_statement(parser, opcode, operands, state):
    """The CrossGL statement of a store of a cooperative matrix or vector, or of a sum into memory, or ``None``."""
    if not opcode.startswith("OpCooperativeVector"):
        return cooperative_matrix_statement(parser, opcode, operands, state)
    given = _VectorOperands(parser, opcode, operands, state)
    if opcode == "OpCooperativeVectorStoreNV":
        return FunctionCallNode(
            "coopVecStore", [given.value(2), given.buffer(0), given.value(1)]
        )
    if opcode == "OpCooperativeVectorReduceSumAccumulateNV":
        return FunctionCallNode(
            "coopVecReduceSumAccumulate",
            [given.value(2), given.buffer(0), given.value(1)],
        )
    if opcode == "OpCooperativeVectorOuterProductAccumulateNV":
        return FunctionCallNode(
            "coopVecOuterProductAccumulate",
            [
                given.value(2),
                given.value(3),
                given.buffer(0),
                given.value(1),
                given.stride(6),
                given.named(4, matrix_layout),
                given.named(5, component_type),
            ],
        )
    return None
