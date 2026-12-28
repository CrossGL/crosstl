"""Array sizes that name a function's own constants, and the ones a target needs as a number.

``const int K = N * 2 + 1; float a[K];`` in a function body is a constant-sized array in C, HLSL, GLSL and MSL (GLSL
4.60 section 4.1.9: the size is a constant integral expression). A function-scope constant is a ``let`` in WGSL,
Slang, Rust and Mojo output, whose value no array type may use, so those generators wrote a declaration that Naga and
slangc reject, or refused it. ``let k = 3; float a[k * 2];`` failed on HLSL, GLSL and SPIR-V too, where the ``let`` is
written as a plain variable. A size that calls a function, ``float a[blocks(8)]`` with a
``constexpr int blocks(int n)``, is a constant in C++ and MSL alone.

:func:`fold_local_extents` replaces each such size by its value for every target. A size that names program constants
only keeps its spelling, except for SPIR-V, Mojo and Rust output, which need the number. The evaluation is the one of
constant initializers (:mod:`.constant_calls`): a size that depends on anything else, such as a specialization
constant or a parameter, is left to the generators. Structure members whose size calls nothing are the business of
:mod:`.constant_extents`.
"""

from __future__ import annotations

from .. import ast as A
from .constant_calls import (
    _UNINITIALIZED,
    _convert,
    _Frame,
    _Unresolved,
    program_evaluators,
)
from .declared_types import _nodes
from .rewrite import child_slot_list, get_child

__all__ = ["fold_local_extents"]

_CARRYING = frozenset({"cgl", "crossgl"})
# Targets whose generators need the number for every size.
_NUMBER_TARGETS = frozenset({"vulkan", "spirv", "mojo", "rust"})
_CONSTANT_QUALIFIERS = frozenset({"const", "constexpr"})
_LARGEST_EXTENT = 2**31 - 1


def fold_local_extents(program, target) -> int:
    """Replace the array sizes of functions and variables that ``target`` cannot name; returns how many."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    if not any(
        isinstance(node, A.ArrayType) and _named(node.size) for node in _nodes(program)
    ):
        return 0
    folder = _Folder(target in _NUMBER_TARGETS)
    for scope, evaluator in program_evaluators(program):
        folder.fold_scope(scope, evaluator)
    return folder.folded


def _named(size):
    return isinstance(size, A.ASTNode) and not isinstance(size, A.LiteralNode)


class _Folder:
    def __init__(self, every_size):
        self.every_size = every_size
        self.evaluator = None
        self.folded = 0

    def fold_scope(self, scope, evaluator):
        """``scope`` is the program or a stage of it."""
        self.evaluator = evaluator
        program = isinstance(scope, A.ShaderNode)
        functions = list(
            getattr(scope, "functions" if program else "local_functions", None) or []
        )
        if not program and scope.entry_point is not None:
            functions.append(scope.entry_point)
        evaluator.frame = _Frame(stage_visible=not program)
        for variable in (
            getattr(scope, "global_variables" if program else "local_variables", None)
            or []
        ):
            self.fold_type(getattr(variable, "var_type", None))
        for constant in getattr(scope, "constants", None) or []:
            self.fold_type(constant.const_type)
        for structure in (
            getattr(scope, "structs" if program else "local_structs", None) or []
        ):
            for member in getattr(structure, "members", None) or []:
                self.fold_type(getattr(member, "member_type", None))
        for function in functions:
            if not isinstance(function, A.FunctionNode):
                continue
            evaluator.frame = _Frame(stage_visible=not program)
            for parameter in function.parameters or []:
                self.fold_type(getattr(parameter, "param_type", None))
                evaluator.frame.declare(parameter.name, None, _UNINITIALIZED)
            self.fold_type(function.return_type)
            self.walk(function.body)
        evaluator.frame = None

    def walk(self, node):
        if isinstance(node, list):
            for item in node:
                self.walk(item)
            return
        if not isinstance(node, A.ASTNode) or isinstance(
            node, (A.FunctionNode, A.StructNode)
        ):
            return
        frame = self.evaluator.frame
        scoped = isinstance(
            node, (A.BlockNode, A.ForNode, A.ForInNode, A.SwitchNode, A.LambdaNode)
        )
        if scoped:
            frame.push()
        if isinstance(node, (A.ForInNode, A.LambdaNode)):
            # A name of the loop's pattern or the lambda's parameters hides a constant.
            for name in _bound_names(node):
                frame.declare(name, None, _UNINITIALIZED)
        if isinstance(node, A.VariableNode):
            self.fold_type(node.var_type)
        for field, key in child_slot_list(node):
            self.walk_child(node, field, key)
        if isinstance(node, A.VariableNode) and node.name:
            frame.declare(node.name, *self.constant_value(node))
        if scoped:
            frame.pop()

    def walk_child(self, node, field, key):
        self.walk(get_child(node, field, key))

    def constant_value(self, variable):
        """The type and value of a local constant, or ``(None, _UNINITIALIZED)`` for any other local."""
        qualifiers = {str(q).lower() for q in variable.qualifiers or []}
        constant = bool(qualifiers & _CONSTANT_QUALIFIERS) or (
            getattr(variable, "is_let_declaration", False) and "mut" not in qualifiers
        )
        if not constant or variable.initial_value is None:
            return None, _UNINITIALIZED
        try:
            value = self.evaluate(variable.initial_value)
            if variable.var_type is not None:
                value = _convert(value, self.evaluator.scalar_type(variable.var_type))
        except _Unresolved:
            return None, _UNINITIALIZED
        return value.type, value.value

    def evaluate(self, expression):
        self.evaluator.steps = self.evaluator.depth = 0
        try:
            return self.evaluator.evaluate(expression)
        except RecursionError:
            raise _Unresolved("the size nests too deeply") from None

    def fold_type(self, type_node):
        if not isinstance(type_node, A.ASTNode):
            return
        for node in list(_nodes(type_node)):
            if not isinstance(node, A.ArrayType) or not _named(node.size):
                continue
            if not (
                self.every_size
                or self.names_a_local(node.size)
                or _calls_a_function(node.size)
            ):
                continue
            try:
                value = self.evaluate(node.size)
            except _Unresolved:
                continue
            if value.type.kind in "iu" and 0 < value.value <= _LARGEST_EXTENT:
                node.size = A.LiteralNode(value.value, A.PrimitiveType("int"))
                self.folded += 1

    def names_a_local(self, size):
        return any(
            isinstance(node, A.IdentifierNode)
            and self.evaluator.frame.find(node.name) is not None
            for node in _nodes(size)
        )


def _calls_a_function(size):
    return any(isinstance(node, A.FunctionCallNode) for node in _nodes(size))


def _bound_names(node):
    if isinstance(node, A.LambdaNode):
        return [getattr(parameter, "name", None) for parameter in node.parameters or []]
    if isinstance(node.pattern, str):
        return [node.pattern]
    return [
        item.name
        for item in _nodes(node.pattern)
        if isinstance(getattr(item, "name", None), str)
    ]
