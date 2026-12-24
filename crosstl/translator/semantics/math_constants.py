"""``M_PI`` and the other ``double`` constants of C's ``<math.h>``.

Only the headers of CUDA and HIP declare them. Metal, Mojo, Slang and WGSL output copied the name, Rust output
multiplied an ``f32`` by an ``f64``, and GLSL output assigned ``x * 3.14159265358979323846LF``, a ``double``, to a
``float``, which GLSL does not convert.

The macro stands for ``3.14159265358979323846``, and an importer reads that literal as one without a suffix: it takes
the type its context requires. The name is now treated alike. It becomes such a literal, except where another operand
or the place the value goes to makes the arithmetic ``double``. There it stays a ``double``, since
``2 * 3.14159265358979323846`` on its own is a ``float``.

A name that the program declares itself keeps its meaning.
"""

from __future__ import annotations

from .. import ast as A
from ..standard_constants import standard_math_constant
from .hub_types import (
    FLOAT32,
    TypeScope,
    call_name,
    element_type_node,
    iter_functions,
    type_from_node,
)
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["lower_double_math_constants"]

# CUDA and HIP declare the names, and CrossGL keeps them.
_KEEPING_TARGETS = frozenset({"cuda", "hip", "cgl", "crossgl"})
# The targets that have double, but whose generator copies the name.
_COPYING_TARGETS = frozenset({"mojo", "slang"})
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})


def lower_double_math_constants(program, target) -> None:
    """Write the ``double`` constants of ``<math.h>`` for ``target``."""
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _DoubleConstants(program, target).run_program()


def _double_constant(expr):
    """The constant that the identifier ``expr`` names, or ``None``."""
    if not isinstance(expr, A.IdentifierNode):
        return None
    constant = standard_math_constant(expr.name)
    is_double = constant is not None and constant.scalar_type == "double"
    return constant if is_double else None


def _is_double(value_type):
    return value_type is not None and value_type.kind == "f" and value_type.bits == 64


def _holds_double(type_node):
    """Whether ``type_node`` is ``double`` or a vector of them, or an array of either."""
    while type_node is not None and type_from_node(type_node) is None:
        type_node = element_type_node(type_node)
    return _is_double(type_from_node(type_node))


class _LiteralScope(TypeScope):
    """Types ``M_PI`` as a literal without a suffix, so that only another operand makes an expression ``double``."""

    def infer(self, expr):
        if _double_constant(expr) is not None and not self.is_declared(expr.name):
            return FLOAT32
        return super().infer(expr)


class _DoubleConstants(ScopedWalker):
    """Rewrites the constants. Each node decides for its children whether it uses their value as a ``double``."""

    infers_locals = True
    scope_type = _LiteralScope

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.double_nodes = set()
        self.returns_double = False
        self.parameter_types = {}
        for function in iter_functions(program):
            types = [parameter_type(item) for item in function.parameters or []]
            self.parameter_types.setdefault(function.name, []).append(types)

    def run_program(self):
        for field in ("constants", "global_variables"):
            for declaration in getattr(self.program, field, None) or []:
                self._walk(declaration)
        for stage in program_stages(self.program):
            self.scope.push()
            for variable in getattr(stage, "local_variables", None) or []:
                self._walk(variable)
            self.scope.pop()
        super().run_program()

    def run(self, function, stage):
        self.returns_double = _holds_double(function.return_type)
        super().run(function, stage)

    def _walk(self, node):
        if node is None:
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            double = self.uses_double(node, field, key)
            if double:
                self.double_nodes.add(id(child))
            constant = _double_constant(child)
            if constant is None or self.scope.is_declared(child.name):
                continue
            if not double or self.target in _COPYING_TARGETS:
                literal_type = A.PrimitiveType("double" if double else "float")
                literal = A.LiteralNode(float(constant.decimal), literal_type)
                set_child(node, field, key, literal)
        super()._walk(node)

    def uses_double(self, node, field, key):
        """Whether ``node`` uses the value of the child in ``field`` as a ``double``."""
        infer = self.scope.infer
        used = id(node) in self.double_nodes
        if isinstance(node, A.BinaryOpNode):
            if node.op in _ARITHMETIC:
                return used or _is_double(infer(node))
            return _is_double(infer(node.left)) or _is_double(infer(node.right))
        if isinstance(node, A.TernaryOpNode):
            return field != "condition" and (used or _is_double(infer(node)))
        if isinstance(node, (A.UnaryOpNode, A.ArrayLiteralNode)):
            return used
        if isinstance(node, A.AssignmentNode):
            return _is_double(infer(node.target))
        if isinstance(node, A.VariableNode):
            return _holds_double(node.var_type)
        if isinstance(node, A.ConstantNode):
            return _holds_double(node.const_type)
        if isinstance(node, A.ReturnNode):
            return self.returns_double
        if isinstance(node, A.CastNode):
            return _holds_double(node.target_type)
        if isinstance(node, A.FunctionCallNode):
            overloads = self.parameter_types.get(call_name(node))
            if overloads is not None:
                return key is not None and any(
                    key < len(types) and _holds_double(types[key])
                    for types in overloads
                )
            values = [node, *(node.arguments or [])]
            return any(_is_double(infer(value)) for value in values)
        return False
