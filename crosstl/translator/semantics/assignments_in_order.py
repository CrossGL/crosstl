"""Assignments whose value and target depend on the order in which they are evaluated.

``a[i++] = i`` stores 0 in ``a[0]`` in CrossGL, HLSL and C++, and 1 in GLSL, Slang and WGSL. Where the target has the
other order than the source, :func:`settle_assignment_order` evaluates what comes first in a statement of its own::

    int assigned_0 = i; a[i++] = assigned_0;        // to GLSL
    int index_0 = i++; a[index_0] = i;              // from GLSL

WGSL output and our SPIR-V output read the old value of ``total += next()`` before the call, so a call that changes
``total`` would lose its change. There the value is computed first, ``int assigned_0 = next(); total += assigned_0;``.
From WGSL, whose old value counts, it becomes ``int old_0 = total; total = old_0 + next();``.
"""

from __future__ import annotations

import re

from .. import ast as A
from .assignment_order import assignment_order
from .hub_types import iter_functions
from .match_values import type_node
from .reference_call_order import FunctionWrites
from .rewrite import clone, iter_subtree_nodes, set_child
from .scoped_walk import ScopedWalker
from .statement_split import StatementSplitter

__all__ = ["settle_assignment_order"]

# The targets that evaluate the indices of the target first.
_TARGET_FIRST = frozenset({"opengl", "glsl", "gles", "opengles", "webgl", "essl"})
# The targets whose generator runs some of the effects in front of the statement, which gives neither order.
_MIXED = frozenset({"slang", "spirv", "vulkan", "wgsl"})
# Targets whose compound assignments read the old value of the target before they evaluate the value.
_READS_TARGET_FIRST = frozenset({"slang", "spirv", "vulkan", "wgsl"})

# Slang copies only swizzles of several components into a temporary.
_SWIZZLE = re.compile(r"[xyzw]{2,4}|[rgba]{2,4}")


def _identifiers(root):
    return {
        node.name
        for node in iter_subtree_nodes(root)
        if isinstance(node, A.IdentifierNode)
    }


class _Effects:
    """The names an expression reads and writes, with those that the functions it calls read and write."""

    def __init__(self, program):
        self.functions = FunctionWrites(program)
        self.groups = {}
        for function in iter_functions(program):
            if getattr(function, "body", None) is not None:
                self.groups.setdefault(function.name, []).append(function)
        self.known = {}

    def of(self, expression):
        reads = _identifiers(expression)
        writes = {write.name for write in self.functions.writes(expression)}
        for name in self._callees([expression]):
            called = self._of_function(name)
            reads |= called[0]
            writes |= called[1]
        return reads, writes - {None}

    def _callees(self, roots):
        return {
            self.functions.key(node)[0]
            for root in roots
            for node in iter_subtree_nodes(root)
            if isinstance(node, A.FunctionCallNode)
        } & set(self.groups)

    def _of_function(self, name):
        """The names of module scope that the functions called ``name`` read and write."""
        if name not in self.known:
            # A function that calls itself adds nothing here that its own body does not have.
            self.known[name] = set(), set()
            reads, writes = set(), set()
            for function in self.groups[name]:
                body = function.body
                roots = body if isinstance(body, list) else [body]
                own = {item.name for item in function.parameters or []}
                for root in roots:
                    own.update(
                        node.name
                        for node in iter_subtree_nodes(root)
                        if isinstance(node, A.VariableNode)
                    )
                for root in roots:
                    found = self.of(root)
                    reads |= found[0] - own
                    writes |= found[1] - own
            self.known[name] = reads, writes
        return self.known[name]


def _indices(target):
    """The nodes that index something in the place ``target``, in the order in which they are evaluated."""
    found = []
    while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
        if isinstance(target, A.ArrayAccessNode):
            found.append(target)
            target = target.array_expr
        else:
            target = target.object_expr
    return found[::-1] if isinstance(target, A.IdentifierNode) else []


def _is_swizzle(target):
    return isinstance(target, A.MemberAccessNode) and bool(
        _SWIZZLE.fullmatch(str(target.member))
    )


def _assignment(statement):
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    return statement if isinstance(statement, A.AssignmentNode) else None


class _Assignments(ScopedWalker):
    """The types of the parts of the assignments in ``wanted``, which it fills in."""

    def __init__(self, program, wanted):
        super().__init__(program)
        self.wanted = wanted
        self.structures = {struct.name for struct in program.structs}

    def visit(self, node):
        if id(node) in self.wanted:
            types = [self._type(access.index_expr) for access in _indices(node.target)]
            place = self._type(node.target)
            stored = self.scope.node_type(node.target)
            if stored is None or (node.operator or "=") != "=":
                stored = self._type(node.value)
            self.wanted[id(node)] = types, stored, place, self._is_member(node.target)

    def _is_member(self, place):
        """Whether ``place`` is a member of a structure, which can be named like a swizzle."""
        if not isinstance(place, A.MemberAccessNode):
            return False
        holder = self.scope.node_type(place.object_expr)
        return getattr(holder, "name", None) in self.structures

    def _type(self, expression):
        declared = self.scope.node_type(expression)
        if declared is not None:
            return declared
        inferred = self.scope.infer(expression)
        return None if inferred is None else type_node(inferred)


class _Settler(StatementSplitter):
    def __init__(self, program, order, source, target):
        super().__init__(program)
        self.order = order
        self.target_first = order.target_first
        # WGSL reads the old value first in every compound assignment (section 9.2.4).
        self.old_value_first = source == "wgsl"
        self.target = target
        self.effects = None
        self.values = set()
        self.types = {}
        self.finding = True

    def parts(self, statement):
        assignment = _assignment(statement)
        if assignment is None:
            return None
        if self.finding:
            if self._depends_on_order(assignment):
                self.types[id(assignment)] = None
            return None
        types = self.types.get(id(assignment))
        if types is None:
            return None
        dependent = id(assignment) in self.values
        old_first = dependent and (
            self.old_value_first
            or (self._may_read_old_value_first(assignment.target) and not types[3])
        )
        if old_first and self.target == "wgsl":
            old_first = dependent = False
        parts = []
        for access, declared in zip(_indices(assignment.target), types[0]):
            if not self.target_first or isinstance(access.index_expr, A.LiteralNode):
                continue
            stored = self.local(
                "index", declared or A.PrimitiveType("int"), access.index_expr
            )
            set_child(access, "index_expr", None, A.IdentifierNode(stored.name))
            parts.append(stored)
        if old_first:
            if types[2] is None:
                return None
            old = self.local("old", types[2], clone(assignment.target))
            total = A.BinaryOpNode(
                A.IdentifierNode(old.name), assignment.operator[:-1], assignment.value
            )
            assignment.operator = "="
            set_child(assignment, "value", None, total)
            parts.append(old)
        elif (dependent or not self.target_first) and types[1] is not None:
            stored = self.local("assigned", types[1], assignment.value)
            set_child(assignment, "value", None, A.IdentifierNode(stored.name))
            parts.append(stored)
        return [*parts, statement] if parts else None

    def _may_read_old_value_first(self, target):
        """Whether the source reads the old value of ``target`` before the value of a compound assignment, unless
        what looks like a swizzle is a member of a structure."""
        return self.old_value_first or (
            self.order.swizzle_read_first and _is_swizzle(target)
        )

    def _depends_on_order(self, assignment):
        indices = [access.index_expr for access in _indices(assignment.target)]
        compound = (assignment.operator or "=") != "=" and (
            self.target in _READS_TARGET_FIRST
            or self._may_read_old_value_first(assignment.target)
        )
        if not any(
            isinstance(node, (A.FunctionCallNode, A.UnaryOpNode, A.AssignmentNode))
            for root in (*indices, assignment.value)
            for node in iter_subtree_nodes(root)
        ) or (
            not compound and all(isinstance(index, A.LiteralNode) for index in indices)
        ):
            return False
        if self.effects is None:
            self.effects = _Effects(self.program)
        reads, writes = self.effects.of(assignment.value)
        if compound and writes & self.effects.of(assignment.target)[0]:
            self.values.add(id(assignment))
            return True
        for index in indices:
            read, written = self.effects.of(index)
            if writes & (read | written) or written & reads:
                return True
        return False


def settle_assignment_order(program, source, target) -> int:
    """Keep the source's order where an assignment depends on it and ``target`` may not have it."""
    if not isinstance(program, A.ShaderNode):
        return 0
    order = assignment_order(program)
    target = str(target or "").lower()
    if (
        target not in _MIXED
        and order.target_first == (target in _TARGET_FIRST)
        and not order.swizzle_read_first
        and source != "wgsl"
    ):
        return 0
    settler = _Settler(program, order, source, target)
    settler.run()
    if not settler.types:
        return 0
    _Assignments(program, settler.types).run_program()
    settler.finding = False
    return settler.run()
