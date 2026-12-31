"""Arguments of ``out`` and ``inout`` parameters that have another type than the parameter.

HLSL and Slang copy such an argument in and out, converting it both ways, so ``void next(inout int v)`` accepts a
``uint``. GLSL converts one way alone, and Metal, SPIR-V and WGSL pass a pointer, which has one type.
:func:`convert_reference_arguments` writes the copies::

    next(count);     ->     int next_v = int(count); next(next_v); count = uint(next_v);

It handles a call in a statement that always makes it: an expression, an assignment or a declaration. A call under a
condition or in a ``return`` is left to the target's own diagnostic.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .builtin_definitions import value_spelling
from .compute_entry_values import _global_names, _unique
from .hub_types import call_name, iter_functions, type_from_node
from .rewrite import call, child_slots, get_child, is_pure
from .scoped_walk import ScopedWalker

__all__ = ["TARGETS", "convert_reference_arguments", "copy_vector_parts"]

TARGETS = frozenset({"metal", "opengl", "spirv", "vulkan", "wgsl"})
_CONDITIONAL = (A.BlockNode, A.TernaryOpNode)


def _writes(parameter):
    qualifiers = {
        str(item).lower()
        for field in ("qualifiers", "resource_qualifiers")
        for item in getattr(parameter, field, None) or []
    }
    return bool(qualifiers & {"inout", "out"})


def _calls(node):
    """The calls a statement always makes, inner ones first."""
    if node is None or isinstance(node, _CONDITIONAL):
        return
    if isinstance(node, A.BinaryOpNode) and node.op in ("&&", "||"):
        yield from _calls(node.left)
        return
    for field, key in child_slots(node):
        yield from _calls(get_child(node, field, key))
    if isinstance(node, A.FunctionCallNode):
        yield node


def _root(node):
    while isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode, A.SwizzleNode)):
        node = next(
            getattr(node, field)
            for field in ("object_expr", "array_expr", "vector_expr")
            if hasattr(node, field)
        )
    return getattr(node, "name", None)


def _mentions(node, name):
    if node is None:
        return 0
    return int(isinstance(node, A.IdentifierNode) and node.name == name) + sum(
        _mentions(get_child(node, field, key), name) for field, key in child_slots(node)
    )


class _Arguments(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.taken = None
        self.count = 0

    def visit(self, node):
        if not isinstance(node, A.BlockNode):
            return
        statements = []
        for statement in node.statements:
            before, after = [], []
            if isinstance(
                statement, (A.AssignmentNode, A.ExpressionStatementNode, A.VariableNode)
            ):
                for found in _calls(statement):
                    self._convert(statement, found, before, after)
            statements += [*before, statement, *after]
        node.statements[:] = statements

    def copies(self, argument, wanted, actual):
        """Whether the call needs a copy of ``argument``."""
        return wanted != actual

    def _convert(self, statement, node, before, after):
        overloads = self.functions.get(call_name(node), [])
        if len(overloads) != 1 or len(overloads[0].parameters or []) != len(
            node.arguments or []
        ):
            return
        # The other arguments of ``f(v.x, v.yz);`` are read before the call as well, whatever they are.
        alone = getattr(statement, "expression", None) is node and all(
            map(is_pure, node.arguments)
        )
        for index, parameter in enumerate(overloads[0].parameters):
            argument = node.arguments[index]
            if not _writes(parameter) or not is_pure(argument):
                continue
            wanted = type_from_node(parameter.param_type)
            actual = self.scope.infer(argument)
            if None in (wanted, actual) or not self.copies(argument, wanted, actual):
                continue
            if wanted.lanes != actual.lanes:
                continue
            if not alone and _mentions(statement, _root(argument)) > _mentions(
                argument, _root(argument)
            ):
                # The statement reads or writes the variable next to the call, in an order the copies would change.
                continue
            if self.taken is None:
                self.taken = _global_names(self.program)
            name = _unique(f"{call_name(node)}_{parameter.name}", self.taken)
            self.taken.add(name)
            copied = call(value_spelling(wanted), [copy.deepcopy(argument)])
            before.append(
                A.VariableNode(
                    name, copy.deepcopy(parameter.param_type), initial_value=copied
                )
            )
            node.arguments[index] = A.IdentifierNode(name)
            returned = call(value_spelling(actual), [A.IdentifierNode(name)])
            after.append(A.AssignmentNode(argument, returned))
            self.count += 1


class _VectorParts(_Arguments):
    """Copies ``v.zw`` and ``v[i]`` of the vectors that the target holds as structures, which are no places there."""

    def __init__(self, program, is_held):
        super().__init__(program)
        self.is_held = is_held

    def copies(self, argument, wanted, actual):
        if isinstance(argument, (A.MemberAccessNode, A.SwizzleNode)):
            return (
                self.is_held(actual)
                and actual.lanes > 1
                and _is_swizzle(argument, self.scope)
            )
        if isinstance(argument, A.ArrayAccessNode):
            held = self.scope.infer(argument.array_expr)
            return self.is_held(held) and held.lanes > 1
        return False


def _is_swizzle(node, scope):
    base = node.vector_expr if isinstance(node, A.SwizzleNode) else node.object_expr
    known = scope.infer(base)
    return known is not None and known.lanes > 1


def copy_vector_parts(program, is_held) -> int:
    """Copy the arguments that a function writes and that are a part of a vector ``is_held`` names."""
    walker = _VectorParts(program, is_held)
    walker.run_program()
    return walker.count


def convert_reference_arguments(program, target) -> int:
    """Copy the arguments whose type differs from their ``out`` parameter's; returns how many."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    walker = _Arguments(program)
    walker.run_program()
    return walker.count
