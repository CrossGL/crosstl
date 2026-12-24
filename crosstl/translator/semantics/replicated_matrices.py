"""Matrices spread across a subgroup, on targets without matrix hardware of that shape.

Metal's ``simdgroup_float8x8`` holds a matrix that the lanes of a SIMD group share. Loading, storing and multiplying it
are collective: every lane of the group reaches the call with the same arguments (MSL 6.7). A shader cannot read a
single element of one, so where the elements live is not visible. Slang, SPIR-V and WGSL output therefore give every
lane the whole matrix, a structure with an array of its elements:

.. code-block:: c

    struct cgl_matrix_float_8x8 { float values[64]; };

Each operation becomes a function on that structure. A load reads the element of row ``r`` and column ``c`` from
``p[(y + r) * stride + x + c]``, or from ``p[c * stride + r]`` when it transposes. The lanes compute equal matrices, so
one store is enough: the first lane writes it. WGSL output lets every lane write, because WGSL allows subgroup functions
only in uniform control flow, which a compiler cannot see in most kernels, and the lanes write equal values.

A matrix that names the lanes its elements live in (a fragment contract), is not shared by a subgroup, or has its
elements read one by one stays as it is, for the generator to lower or refuse.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from .hub_types import HubType, call_name, type_from_node
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker
from .structured_layouts import _parse

__all__ = ["replicate_subgroup_matrices"]

_TARGETS = frozenset({"slang", "vulkan", "spirv", "wgsl"})
_ELEMENTS = {
    HubType("f", 32): "float",
    HubType("f", 16): "half",
    HubType("i", 32): "int",
    HubType("u", 32): "uint",
}
_ELEMENTWISE = {
    "elementwise_add": "+",
    "elementwise_subtract": "-",
    "elementwise_multiply": "*",
}
_PREFIX = "cgl_matrix_"
_CONTRACT = (
    "fragment_layout",
    "subgroup_size",
    "elements_per_lane",
    "fragment_provenance",
    "fragment_mapping",
)


class _Unsupported(Exception):
    """A matrix or an operation that this pass leaves to the generator."""


def _number(value):
    value = getattr(value, "value", value)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _Unsupported("a dimension that is no number")
    return value


def _shape(matrix):
    """``(element type, rows, columns)`` of a cooperative matrix type."""
    element = _ELEMENTS.get(type_from_node(matrix.element_type))
    if (
        element is None
        or str(matrix.scope) != "subgroup"
        or str(matrix.use) != "unspecified"
        or any(getattr(matrix, field, None) is not None for field in _CONTRACT)
    ):
        raise _Unsupported("a matrix with a layout of its own")
    return element, _number(matrix.rows), _number(matrix.cols)


def _name(shape):
    element, rows, columns = shape
    return f"{_PREFIX}{element}_{rows}x{columns}"


def _struct_text(shape):
    element, rows, columns = shape
    return f"struct {_name(shape)} {{ {element} values[{rows * columns}]; }};"


class _Operations(ScopedWalker):
    """Replaces the matrix operations by calls of helper functions."""

    def __init__(self, program, target):
        super().__init__(program)
        self.stores_once = target != "wgsl"
        self.helpers = {}  # Name -> text.
        self.shapes = {}  # id(call) -> (call, the shape of the matrix it returns).

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        # The operands of an operation are lowered before the operation itself, when it was visited.
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.CooperativeMatrixOpNode):
                set_child(node, field, key, self._lowered(child))

    def _shape_of(self, expression):
        """The shape of the matrix ``expression`` is."""
        if id(expression) in self.shapes:
            return self.shapes[id(expression)][1]
        if isinstance(expression, A.TernaryOpNode):
            return self._shape_of(expression.true_expr)
        if isinstance(expression, A.FunctionCallNode):
            declared = self.scope.functions.get(call_name(expression))
        else:
            declared = self.scope.node_type(expression)
        if isinstance(declared, A.ReferenceType):
            declared = declared.referenced_type
        if not isinstance(declared, A.CooperativeMatrixType):
            raise _Unsupported("an operand that is no known matrix")
        return _shape(declared)

    def _lowered(self, node):
        arguments, operation = list(node.arguments), node.operation
        if operation == "load":
            matrix, pointer, *place = arguments
            shape = self._shape_of(matrix)
            loaded = self._helper("load", _load_text, shape)
            return A.AssignmentNode(matrix, call(loaded, [pointer, *_place(place)]))
        if operation == "store":
            pointer, matrix, *place = arguments
            store = self._helper("store", self._store_text, self._shape_of(matrix))
            return call(store, [pointer, matrix, *_place(place)])
        if not isinstance(node.result_type, A.CooperativeMatrixType):
            raise _Unsupported("an operation without a type")
        shape = _shape(node.result_type)
        destination = None
        if operation in ("fill", "diagonal"):
            result = call(self._helper(operation, _TEXTS[operation], shape), arguments)
        elif operation == "negate" or operation in _ELEMENTWISE:
            if any(self._shape_of(argument) != shape for argument in arguments):
                raise _Unsupported("operands of different shapes")
            text = _TEXTS.get(operation) or _elementwise_text(operation)
            result = call(self._helper(operation, text, shape), arguments)
        elif operation in ("multiply", "multiply_accumulate"):
            if operation == "multiply_accumulate" and len(arguments) == 4:
                destination, *arguments = arguments
                shape = self._shape_of(destination)
            shapes = [self._shape_of(argument) for argument in arguments]
            helper = self._helper(operation, _product_text, shape, *shapes)
            result = call(helper, arguments)
        else:
            raise _Unsupported(operation)
        self.shapes[id(result)] = result, shape
        if destination is not None:
            return A.AssignmentNode(destination, result)
        return result

    def _helper(self, operation, text, *shapes):
        name = "_".join(
            [f"cgl_matrix_{operation}", *(_name(s)[len(_PREFIX) :] for s in shapes)]
        )
        if name not in self.helpers:
            self.helpers[name] = text(name, *shapes)
        return name

    def _store_text(self, name, shape):
        once = "if (!WaveIsFirstLane()) { return; } " if self.stores_once else ""
        return (
            f"void {name}({shape[0]}* memory, {_name(shape)} m, int stride, int x, int y, bool transposed) {{ {once}"
            + _loops(shape, f"memory[{_ELEMENT_PLACE}] = m.values[{_at(shape)}];")
            + " }"
        )


_ELEMENT_PLACE = "transposed ? c * stride + r : (y + r) * stride + x + c"


def _at(shape):
    return f"r * {shape[2]} + c"


def _loops(shape, body):
    return f"for (int r = 0; r < {shape[1]}; r++) {{ for (int c = 0; c < {shape[2]}; c++) {{ {body} }} }}"


def _function(name, shape, parameters, body):
    return (
        f"{_name(shape)} {name}({parameters}) {{ {_name(shape)} result; "
        f"{_loops(shape, body)} return result; }}"
    )


def _load_text(name, shape):
    return _function(
        name,
        shape,
        f"{shape[0]}* memory, int stride, int x, int y, bool transposed",
        f"result.values[{_at(shape)}] = memory[{_ELEMENT_PLACE}];",
    )


def _fill_text(name, shape):
    body = f"result.values[{_at(shape)}] = value;"
    return _function(name, shape, f"{shape[0]} value", body)


def _diagonal_text(name, shape):
    element = shape[0]
    body = f"result.values[{_at(shape)}] = r == c ? value : {element}(0);"
    return _function(name, shape, f"{element} value", body)


def _negate_text(name, shape):
    body = f"result.values[{_at(shape)}] = -m.values[{_at(shape)}];"
    return _function(name, shape, f"{_name(shape)} m", body)


def _elementwise_text(operation):
    sign = _ELEMENTWISE[operation]

    def text(name, shape):
        at, matrix = _at(shape), _name(shape)
        body = f"result.values[{at}] = a.values[{at}] {sign} b.values[{at}];"
        return _function(name, shape, f"{matrix} a, {matrix} b", body)

    return text


def _product_text(name, shape, left, right, addend=None):
    """``a * b`` or ``a * b + c``; products of ``half`` are summed in ``float``."""
    rows, inner, columns = left[1], left[2], right[2]
    if right[1] != inner or shape[1:] != (rows, columns):
        raise _Unsupported("the shapes of a product")
    if addend is not None and addend[1:] != shape[1:]:
        raise _Unsupported("the shape of the addend")
    wide = "float" if shape[0] in ("float", "half") else shape[0]
    parameters = f"{_name(left)} a, {_name(right)} b"
    start = f"{wide}(0)"
    if addend is not None:
        parameters += f", {_name(addend)} addend"
        start = f"{wide}(addend.values[{_at(shape)}])"
    body = (
        f"{wide} sum = {start}; for (int k = 0; k < {inner}; k++) {{ "
        f"sum += {wide}(a.values[r * {inner} + k]) * {wide}(b.values[k * {columns} + c]); }} "
        f"result.values[{_at(shape)}] = {shape[0]}(sum);"
    )
    return _function(name, shape, parameters, body)


_TEXTS = {"fill": _fill_text, "diagonal": _diagonal_text, "negate": _negate_text}


def _place(arguments):
    """The stride, the first column and row, and the transpose flag of a load or store."""
    stride, origin, transposed = [*arguments, *[None] * (3 - len(arguments))]
    if stride is None:
        raise _Unsupported("a transfer without a stride")
    zero, no = A.LiteralNode(0, A.PrimitiveType("int")), A.PrimitiveType("bool")
    if transposed is None:
        transposed = A.LiteralNode(False, no)
    if origin is None or getattr(origin, "value", None) == 0:
        return [call("int", [stride]), zero, copy.deepcopy(zero), transposed]
    if getattr(transposed, "value", None) is not False:
        raise _Unsupported("a transposed transfer from an origin")
    if isinstance(origin, A.FunctionCallNode) and len(origin.arguments) == 2:
        x, y = origin.arguments
    elif isinstance(origin, A.IdentifierNode):
        x, y = (A.MemberAccessNode(copy.deepcopy(origin), name) for name in "xy")
    else:
        raise _Unsupported("an origin that is not written as two numbers")
    return [*(call("int", [value]) for value in (stride, x, y)), transposed]


def _named(value, shapes):
    """``value`` with every matrix type in its fields replaced by the name of its structure."""
    if isinstance(value, A.CooperativeMatrixType):
        shape = _shape(value)
        shapes[shape] = None
        return A.NamedType(_name(shape))
    if isinstance(value, list):
        value[:] = [_named(item, shapes) for item in value]
    elif isinstance(value, tuple):
        return tuple(_named(item, shapes) for item in value)
    return value


def replicate_subgroup_matrices(program, target) -> None:
    """Give every lane the whole of each subgroup matrix of ``program``, or leave a program with another matrix."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    if not any(isinstance(v, _MATRIX_NODES) for v in walk_ast_values(program)):
        return
    work = copy.deepcopy(program)
    operations, shapes = _Operations(work, target), {}
    try:
        operations.run_program()
        for value in list(walk_ast_values(work)):
            for field, held in list(getattr(value, "__dict__", {}).items()):
                if isinstance(held, (A.CooperativeMatrixType, list, tuple)):
                    setattr(value, field, _named(held, shapes))
        if any(isinstance(v, _MATRIX_NODES) for v in walk_ast_values(work)):
            return
    except _Unsupported:
        return
    parsed = _parse([*map(_struct_text, shapes), *operations.helpers.values()])
    work.structs = [*parsed.structs, *(work.structs or [])]
    work.functions = [*parsed.functions, *(work.functions or [])]
    vars(program).update(vars(work))


_MATRIX_NODES = (A.CooperativeMatrixType, A.CooperativeMatrixOpNode)
