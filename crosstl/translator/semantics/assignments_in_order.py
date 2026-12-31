"""Assignments whose value and target depend on the order in which they are evaluated.

``a[i++] = i`` stores 0 in ``a[0]`` in CrossGL, HLSL and C++, and 1 in GLSL, Slang and WGSL. Where the target has the
other order than the source, :func:`settle_assignment_order` evaluates what comes first in a statement of its own::

    int assigned_0 = i; a[i++] = assigned_0;        // to GLSL
    int index_0 = i++; a[index_0] = i;              // from GLSL

WGSL output and our SPIR-V output read the old value of ``total += next()`` before the call, so a call that changes
``total`` would lose its change. There the value is computed first, ``int assigned_0 = next(); total += assigned_0;``.
From WGSL, whose old value counts, it becomes ``int old_0 = total; total = old_0 + next();``.

DXC evaluates the subscripts of ``n[i][i++] = x`` from the last to the first, and the other languages from the first to
the last (:mod:`.subscript_order`). Where that decides which element is written, they are evaluated in the source's order
as well.

``a[i] += next(i)`` on signed integers is written ``a[i] = a[i] + next(i)`` with a conversion around the addition, which
reads the element before the call that selects another one. There the value is computed first as well.

An assignment inside an expression or the header of a loop has no statement of its own. It becomes a comma expression::

    int assigned_0; for (; k < 4; assigned_0 = i, a[i++] = assigned_0) { ... }
"""

from __future__ import annotations

import re

from .. import ast as A
from .assignment_order import assignment_order
from .expression_effects import ExpressionEffects
from .hub_types import call_name
from .match_values import type_node
from .rewrite import (
    child_slot_list,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import ScopedWalker
from .signed_system_value_members import signed_system_value_members
from .statement_split import StatementSplitter, is_body
from .subscript_order import evaluated_subscripts

__all__ = ["settle_assignment_order"]

# The targets that evaluate the indices of the target first.
_TARGET_FIRST = frozenset({"opengl", "glsl", "gles", "opengles", "webgl", "essl"})
# The targets whose generator runs some of the effects in front of the statement, which gives neither order.
_MIXED = frozenset({"slang", "spirv", "vulkan", "wgsl"})
# The targets whose compilers may take either order. C leaves it open, and g++ evaluates the subscript of
# ``a[i] = next(i)`` first where C++17 wants the value first ([expr.ass]/1).
_ANY_SIDE_FIRST = _MIXED | {"cuda", "hip", "opencl"}
# Targets whose compound assignments read the old value of the target before they evaluate the value.
_READS_TARGET_FIRST = frozenset({"slang", "spirv", "vulkan", "wgsl"})

# DXC evaluates ``b`` before ``a`` in ``n[a][b]`` of an array.
_LAST_SUBSCRIPT_FIRST = frozenset({"directx", "hlsl"})
# A matrix has its rows as the last subscripts in the tree, and as the first in these sources.
_ROWS_FIRST = _LAST_SUBSCRIPT_FIRST | {"slang"}
# C leaves the order of the subscripts open.
_ANY_SUBSCRIPT_FIRST = _MIXED | {"opencl"}
# The compound operators whose signed form is written with the target on both sides, and the targets that read the
# target in a step of its own there.
_WRITTEN_OUT = frozenset({"+=", "-=", "*="})
_KEEPS_VALUE = frozenset({"cuda", "hip"})
_FLOATING = re.compile(r"b?float|half|double|min(16|10)float|vec|d?mat|bvec|bool")
# Nothing in these is evaluated as a part of the statement around them.
_NOT_ENTERED = (A.BlockNode, A.LambdaNode, A.MatchNode)

# Slang copies only swizzles of several components into a temporary.
_SWIZZLE = re.compile(r"[xyzw]{2,4}|[rgba]{2,4}")


def _indices(target):
    """The nodes that index something in the place ``target``, from the first to the last."""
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
        self.order = assignment_order(program)
        self.structures = {struct.name for struct in program.structs}

    def visit(self, node):
        if id(node) in self.wanted:
            indices = []
            if _indices(node.target):
                indices = [
                    (access, self._type(access.index_expr))
                    for access in evaluated_subscripts(
                        node.target, self.order, self.scope.node_type
                    )
                ]
            place = self._type(node.target)
            stored = self.scope.node_type(node.target)
            if stored is None or (node.operator or "=") != "=":
                stored = self._type(node.value)
            member = self._member(node.target)
            self.wanted[id(node)] = indices, stored, place, member

    def _member(self, place):
        """The structure and member of ``place``. A member can be named like a swizzle."""
        if not isinstance(place, A.MemberAccessNode):
            return None
        owner = getattr(self.scope.node_type(place.object_expr), "name", None)
        return (owner, place.member) if owner in self.structures else None

    def _type(self, expression):
        declared = self.scope.node_type(expression)
        if declared is not None:
            return declared
        inferred = self.scope.infer(expression)
        return None if inferred is None else type_node(inferred)


def _is_integer(declared):
    """Whether ``declared`` holds integers, or may do so."""
    while getattr(declared, "element_type", None) is not None:
        declared = declared.element_type
    return not _FLOATING.match(str(getattr(declared, "name", "")))


def _conflict(first, second):
    """Whether two expressions, given by the names they read and write, depend on which one is evaluated first."""
    return bool(first[1] & (second[0] | second[1]) or second[1] & first[0])


def _own_assignments(statement):
    """The slots of the assignments that ``statement`` evaluates inside an expression, inner ones first."""
    whole = _assignment(statement)

    def visit(node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if (
                not isinstance(child, A.ASTNode)
                or isinstance(child, _NOT_ENTERED)
                or is_body(node, field)
            ):
                continue
            yield from visit(child)
            if isinstance(child, A.AssignmentNode) and child is not whole:
                yield node, field, key

    if isinstance(statement, A.ASTNode) and not isinstance(statement, _NOT_ENTERED):
        yield from visit(statement)


class _Settler(StatementSplitter):
    def __init__(self, program, order, source, target, sides_differ):
        super().__init__(program)
        self.order = order
        self.target_first = order.target_first
        # Whether the target can evaluate the value and the place of an assignment in another order.
        self.sides_differ = sides_differ
        self.subscripts_differ = _subscripts_differ(source, target)
        # WGSL reads the old value first in every compound assignment (section 9.2.4).
        self.old_value_first = source == "wgsl"
        self.target = target
        self.effects = None
        self.values = set()
        self.written_out = set()
        self.signed_members = None
        # For a possible signed store, retain any independent need to order its operands.
        self.expanded = {}
        self.subscripts = set()
        self.types = {}
        self.finding = True

    def parts(self, statement):
        if self.finding and isinstance(statement, A.ExpressionStatementNode):
            self._write_as_assignment(statement)
        before = []
        for holder, field, key in list(_own_assignments(statement)):
            assignment = get_child(holder, field, key)
            steps = []
            for stored in self._evaluated_before(assignment, True):
                steps.append(
                    A.AssignmentNode(
                        A.IdentifierNode(stored.name), stored.initial_value
                    )
                )
                stored.initial_value = None
                before.append(stored)
            if steps:
                ordered = A.CommaExpressionNode([*steps, assignment])
                ordered.source_location = getattr(assignment, "source_location", None)
                set_child(holder, field, key, ordered)
        assignment = _assignment(statement)
        if assignment is not None:
            before += self._evaluated_before(assignment, False)
        return [*before, statement] if before else None

    def _write_as_assignment(self, statement):
        """Write ``buffer_store(b, i, v)``, as the Metal reader spells ``b[i] = v``, as an assignment where its order
        matters."""
        store = statement.expression
        if call_name(store) != "buffer_store" or len(store.arguments) != 3:
            return
        buffer, index, value = store.arguments
        if not isinstance(buffer, A.IdentifierNode) or not any(
            isinstance(node, (A.FunctionCallNode, A.UnaryOpNode, A.AssignmentNode))
            for side in (index, value)
            for node in iter_subtree_nodes(side)
        ):
            return
        if self.effects is None:
            self.effects = ExpressionEffects(self.program)
        if _conflict(self.effects.of(value), self.effects.of(index)):
            statement.expression = A.AssignmentNode(
                A.ArrayAccessNode(buffer, index), value
            )

    def _may_expand_member(self, assignment):
        """A signed compound store may become ``a[i].x = int(a[i].x) / value``.

        Its index call must run only once and any change ``value`` makes to the member must precede the read.
        The type walk below distinguishes members from unrelated fields with the same name.
        """
        if not (
            isinstance(assignment.target, A.MemberAccessNode)
            and (assignment.operator or "=") != "="
            and (self.target == "wgsl" or assignment.operator in ("/=", "%=", ">>="))
        ):
            return False
        if self.signed_members is None:
            self.signed_members = signed_system_value_members(self.program, self.target)
        return bool(self.signed_members) and (
            not is_pure(assignment.value)
            or any(
                not is_pure(access.index_expr) for access in _indices(assignment.target)
            )
        )

    def _evaluated_before(self, assignment, nested):
        """The locals that hold what ``assignment`` has to evaluate first, which it reads from then on."""
        if self.finding:
            required = self._depends_on_order(assignment, nested)
            expands = self._may_expand_member(assignment)
            if expands:
                self.expanded[id(assignment)] = required
            if required or expands:
                self.types[id(assignment)] = None
            return []
        types = self.types.get(id(assignment))
        if types is None or (
            id(assignment) in self.written_out and not _is_integer(types[2])
        ):
            return []
        dependent = id(assignment) in self.values
        subscripts = id(assignment) in self.subscripts
        if id(assignment) in self.expanded:
            if types[3] in self.signed_members:
                subscripts = True
                dependent = dependent or not is_pure(assignment.value)
            elif not self.expanded[id(assignment)]:
                return []
        old_first = dependent and (
            self.old_value_first
            or (self._may_read_old_value_first(assignment.target) and not types[3])
        )
        if old_first and self.target == "wgsl":
            old_first = dependent = False
        if old_first and types[2] is None:
            return []
        indices = []
        if self.target_first or subscripts:
            for access, declared in types[0]:
                if isinstance(access.index_expr, A.LiteralNode):
                    continue
                stored = self.local(
                    "index", declared or A.PrimitiveType("int"), access.index_expr
                )
                set_child(access, "index_expr", None, A.IdentifierNode(stored.name))
                indices.append(stored)
        if old_first:
            old = self.local("old", types[2], clone(assignment.target))
            total = A.BinaryOpNode(
                A.IdentifierNode(old.name), assignment.operator[:-1], assignment.value
            )
            assignment.operator = "="
            set_child(assignment, "value", None, total)
            return [*indices, old]
        if (dependent or not self.target_first) and types[1] is not None:
            if isinstance(assignment.value, A.LiteralNode):
                return indices
            stored = self.local("assigned", types[1], assignment.value)
            set_child(assignment, "value", None, A.IdentifierNode(stored.name))
            return [*indices, stored] if self.target_first else [stored, *indices]
        return indices

    def _may_read_old_value_first(self, target):
        """Whether the source reads the old value of ``target`` before the value of a compound assignment, unless
        what looks like a swizzle is a member of a structure."""
        return self.old_value_first or (
            self.order.swizzle_read_first and _is_swizzle(target)
        )

    def _depends_on_order(self, assignment, nested):
        indices = [access.index_expr for access in _indices(assignment.target)]
        compound = (assignment.operator or "=") != "=" and (
            self.target in _READS_TARGET_FIRST
            or self._may_read_old_value_first(assignment.target)
        )
        written_out = (
            assignment.operator in _WRITTEN_OUT and self.target not in _KEEPS_VALUE
        )
        if not any(
            isinstance(node, (A.FunctionCallNode, A.UnaryOpNode, A.AssignmentNode))
            for root in (*indices, assignment.value)
            for node in iter_subtree_nodes(root)
        ) or (
            not compound
            and not (nested and written_out)
            and all(isinstance(index, A.LiteralNode) for index in indices)
        ):
            return False
        if self.effects is None:
            self.effects = ExpressionEffects(self.program)
        value = self.effects.of(assignment.value)
        places = [self.effects.of(index) for index in indices]
        # An assignment that is written out would evaluate its subscripts twice.
        if (self.subscripts_differ or assignment.operator in _WRITTEN_OUT) and any(
            _conflict(first, second)
            for position, first in enumerate(places)
            for second in places[position + 1 :]
        ):
            self.subscripts.add(id(assignment))
        if (
            self.sides_differ
            and compound
            and value[1] & self.effects.of(assignment.target)[0]
        ):
            self.values.add(id(assignment))
            return True
        if id(assignment) in self.subscripts or (
            self.sides_differ and any(_conflict(value, place) for place in places)
        ):
            return True
        if written_out and (
            value[1] & self.effects.of(assignment.target)[0]
            if nested
            else any(value[1] & place[0] for place in places)
        ):
            # :mod:`.compound_values` keeps the value of a statement that writes the variable itself.
            self.values.add(id(assignment))
            self.written_out.add(id(assignment))
            return True
        return False


def _subscripts_differ(source, target):
    """Whether ``target`` can evaluate the subscripts of a place in another order than ``source``."""
    return (
        target in _ANY_SUBSCRIPT_FIRST
        or source in _ROWS_FIRST
        or target in _LAST_SUBSCRIPT_FIRST
    )


def settle_assignment_order(program, source, target) -> int:
    """Keep the source's order where an assignment depends on it and ``target`` may not have it."""
    if not isinstance(program, A.ShaderNode):
        return 0
    order = assignment_order(program)
    target = str(target or "").lower()
    sides_differ = (
        target in _ANY_SIDE_FIRST
        or order.target_first != (target in _TARGET_FIRST)
        or order.swizzle_read_first
        or source == "wgsl"
    )
    settler = _Settler(program, order, source, target, sides_differ)
    settler.run()
    if not settler.types:
        return 0
    _Assignments(program, settler.types).run_program()
    settler.finding = False
    return settler.run()
