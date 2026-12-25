"""GLSL's cooperative vectors (GL_NV_cooperative_vector) and long vectors (GL_EXT_long_vector) as CrossGL's.

``coopvecNV<T, N>`` becomes ``CoopVec<T, N>``, whose operators, constructors and functions of the elements are GLSL's.
The functions of the extension write their result through their first argument; CrossGL's return it::

    coopVecLoadNV(v, buf, offset);            v = coopVecLoad<N, T>(&buf[0], offset);
    coopVecMatMulNV(r, v, type, matrix, ...); r = coopVecMatMulPacked<T, M>(v, type, K, &matrix[0], ...);
    v.length()                                N

``vector<T, N>`` with more than four elements becomes the same type. Constants of the extension become the enumeration members they stand for.
"""

from __future__ import annotations

import re

from crosstl.translator.cooperative_vector_names import (
    COMPONENT_TYPES,
    MATRIX_LAYOUTS,
    component_type,
    matrix_layout,
)
from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

from .cooperative_matrix_import import _Import
from .OpenglAst import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    MemberAccessNode,
    NumberNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["GlslCooperativeVectorError", "import_cooperative_vectors"]

_SOURCE_TYPE = re.compile(r"^(coopvecNV|vector)<(.*)>$")
_VECTOR = "CoopVec<"
_CONSTANTS = {
    **{f"gl_ComponentType{name}NV": number for number, name in COMPONENT_TYPES.items()},
    **{
        f"gl_CooperativeVectorMatrixLayout{name}NV": number
        for number, name in MATRIX_LAYOUTS.items()
    },
}


class GlslCooperativeVectorError(TranslationDiagnostic):
    """A use of a cooperative vector that CrossGL has no form for."""

    code = f"{CODE_PREFIX}glsl-cooperative-vector-unsupported"


def import_cooperative_vectors(importer, shader) -> None:
    """Rewrite the cooperative vectors of ``shader`` in place."""
    pass_ = _VectorImport(importer, shader)
    if pass_.convert_types(shader):
        pass_.run()


class _VectorImport(_Import):
    """The walk over the program is that of cooperative matrices; ``matrix_of`` gives the type of a vector here."""

    def __init__(self, importer, shader):
        super().__init__(importer, shader)
        self.constants.update(_CONSTANTS)

    def matrix_type(self, text):
        match = _SOURCE_TYPE.match(text.strip())
        if match is None:
            return None
        element, _, count = match.group(2).partition(",")
        if not count:
            raise GlslCooperativeVectorError(f"the type '{text}' has no length")
        length = int(self.integer(count, text))
        if match.group(1) == "vector" and length <= 4:
            return f"vector<{element.strip()},{length}>"
        return f"{_VECTOR}{element.strip()},{length}>"

    def refuse_size(self, text, owner):
        raise GlslCooperativeVectorError(
            f"'{text.strip()}' in the cooperative vector type '{owner}' is not a constant this translation knows; a "
            "vector needs a length that no specialization constant changes"
        )

    def matrix_of(self, node):
        if isinstance(node, TernaryOpNode):
            return self.matrix_of(node.true_expr)
        if isinstance(node, AssignmentNode):
            return self.matrix_of(node.left)
        declared = self.types.type_of(node) or ""
        return declared if declared.startswith(_VECTOR) else None

    # CrossGL has the operators of the elements and the access to one of them.

    def binary(self, node):
        return node

    unary = assignment = binary

    def rewritten(self, node):
        if isinstance(node, ArrayAccessNode):
            node.array, node.index = self.visit(node.array), self.visit(node.index)
            return node
        return super().rewritten(node)

    def function(self, node):
        name = node.name.name if isinstance(node.name, VariableNode) else node.name
        if isinstance(name, MemberAccessNode):
            vector = self.matrix_of(name.object) if name.member == "length" else None
            return node if vector is None else NumberNode(self.parts(vector)[1])
        if (
            not isinstance(name, str)
            or not name.startswith("coopVec")
            or name in self.glsl_function_return_types
        ):
            return node
        arguments = list(node.args)
        operation = {
            "coopVecLoadNV": self.load,
            "coopVecStoreNV": self.store,
            "coopVecMatMulNV": self.product,
            "coopVecMatMulAddNV": self.product,
            "coopVecOuterProductAccumulateNV": self.outer_product,
            "coopVecReduceSumAccumulateNV": self.reduction,
        }.get(name)
        if operation is None:
            raise GlslCooperativeVectorError(f"the function '{name}'")
        return operation(name, arguments)

    @staticmethod
    def parts(vector):
        """The element type and the length that the type ``vector`` names."""
        element, _, count = vector[len(_VECTOR) : -1].partition(",")
        return element.strip(), count.strip()

    def vector(self, name, arguments, counts):
        """The element type and the length of the first argument, once there are as many as ``counts`` allows."""
        found = self.matrix_of(arguments[0]) if arguments else None
        if found is None or len(arguments) not in counts:
            raise GlslCooperativeVectorError(
                f"'{name}' with {len(arguments)} arguments, the first of the type {found or 'of no vector'}"
            )
        return self.parts(found)

    @staticmethod
    def buffer(node):
        return UnaryOpNode("&", ArrayAccessNode(node, NumberNode("0")))

    def named(self, node, names, what):
        """The enumeration member that the constant ``node`` stands for."""
        found = names(self.constant(node))
        if found is None:
            raise GlslCooperativeVectorError(f"{what} that is not a known constant")
        return VariableNode("", found)

    def component(self, node):
        return self.named(node, component_type, "a component type")

    def layout(self, node):
        return self.named(node, matrix_layout, "a matrix layout")

    def load(self, name, arguments):
        element, count = self.vector(name, arguments, (3,))
        vector, memory, offset = arguments
        value = FunctionCallNode(
            f"coopVecLoad<{count}, {element}>", [self.buffer(memory), offset]
        )
        return AssignmentNode(vector, value)

    def store(self, name, arguments):
        self.vector(name, arguments, (3,))
        vector, memory, offset = arguments
        return FunctionCallNode("coopVecStore", [vector, self.buffer(memory), offset])

    def product(self, name, arguments):
        element, count = self.vector(name, arguments, (11, 14))
        result, vector, read_as, matrix, offset, matrix_type = arguments[:6]
        rest = arguments[6:]
        bias = []
        if len(rest) == 8:
            memory, bias_offset, bias_type = rest[:3]
            bias = [self.buffer(memory), bias_offset, self.component(bias_type)]
            rest = rest[3:]
        rows, columns, layout, transposed, stride = rest[:5]
        if len(rest) != 5 or bool(bias) != ("Add" in name):
            raise GlslCooperativeVectorError(
                f"'{name}' with {len(arguments)} arguments"
            )
        if self.constant(rows) != int(count):
            raise GlslCooperativeVectorError(
                f"'{name}' of a matrix whose number of rows is not {count}, the length of the result"
            )
        columns, transposed = self.constant(columns), self.constant(transposed)
        if columns is None or transposed is None:
            raise GlslCooperativeVectorError(
                f"'{name}' of a matrix whose shape is not a known constant"
            )
        given = [vector, self.component(read_as), NumberNode(str(columns))]
        given += [self.buffer(matrix), offset, self.component(matrix_type), *bias]
        given += [self.layout(layout)]
        given += [VariableNode("", "true" if transposed else "false"), stride]
        function = "coopVecMatMulAddPacked" if bias else "coopVecMatMulPacked"
        value = FunctionCallNode(f"{function}<{element}, {count}>", given)
        return AssignmentNode(result, value)

    def outer_product(self, name, arguments):
        self.vector(name, arguments, (7,))
        left, right, memory, offset, stride, layout, kind = arguments
        given = [left, right, self.buffer(memory), offset, stride]
        return FunctionCallNode(
            "coopVecOuterProductAccumulate",
            [*given, self.layout(layout), self.component(kind)],
        )

    def reduction(self, name, arguments):
        self.vector(name, arguments, (3,))
        vector, memory, offset = arguments
        return FunctionCallNode(
            "coopVecReduceSumAccumulate", [vector, self.buffer(memory), offset]
        )
