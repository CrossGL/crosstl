"""Changes to the variable that an assignment has just written.

In C++ an assignment and a prefix ``++`` are the variable that they change (C++14 [expr.ass], [expr.pre.incr]), so an
expression can change it once more, give it to a function that changes it, or name it in a reference::

    (total += value) *= weight;        advance(++index);        thread float& last = (sum = next);

In GLSL and WGSL they are values, HLSL has them as variables only for some of these, and the SPIR-V output found no
storage to write. :func:`write_after_assignments` makes the first change by itself and then uses the variable::

    total += value; total *= weight;        ++index; advance(index);        sum = next; thread float& last = sum;

Inside a larger expression the two become ``(total += value, total *= weight)``. The variable is then evaluated twice,
so an index with an effect is stored first: ``(values[i++] = x) *= 2`` changes ``i`` once. Where no statement can stand,
as in a loop's condition, such an index leaves the expression as it is.
"""

from __future__ import annotations

from .. import ast as A
from .conditional_places import accessed_object, child_slot
from .hub_types import call_name, iter_functions
from .reference_call_order import argument_reference
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .statement_split import StatementSplitter, expression_statement

__all__ = ["write_after_assignments"]

_STEPS = frozenset({"++", "--"})
# In C and C++ the pointee of an assigned pointer is a variable, although the assignment is a value in C.
_POINTER_TARGETS = frozenset({"metal", "cuda", "hip", "opencl"})
# The statements whose value is evaluated before anything else happens, and the field that has it.
_WITH_VALUES = {
    A.AssignmentNode: "value",
    A.ReturnNode: "value",
    A.VariableNode: "initial_value",
}


def write_after_assignments(program, target) -> int:
    """Separate each change of an assignment's variable from the assignment, in place; returns how many there were."""
    target = str(target or "").lower()
    if target in ("", "cgl", "crossgl") or not isinstance(program, A.ShaderNode):
        return 0
    pointers = target in _POINTER_TARGETS
    functions = [
        function
        for function in iter_functions(program)
        if function.body is not None and _uses_changed_places(function, pointers)
    ]
    if not functions:
        return 0
    places = _Places(program, pointers)
    places.run()
    for function in functions:
        places.within_expressions(function)
    return places.changed


def _changes(node):
    """Whether ``node`` is a variable that it has changed."""
    return isinstance(node, A.AssignmentNode) or (
        isinstance(node, A.UnaryOpNode)
        and node.operator in _STEPS
        and not node.is_postfix
    )


def _changed_place(node, pointers):
    """The change that ``node`` designates the variable of, or a part of, and the access that contains it.

    With ``pointers``, ``(++p)->x`` and ``*++p`` are places of their own.
    """
    parent = None
    while node is not None and not _changes(node):
        if pointers and (
            isinstance(node, A.PointerAccessNode)
            or (isinstance(node, A.UnaryOpNode) and node.operator == "*")
        ):
            return None, None
        parent, node = node, accessed_object(node)
    return node, parent


def _uses_changed_places(function, pointers):
    """Whether ``function`` may use an assignment as a variable; a call may take it by reference."""
    body = function.body if isinstance(function.body, list) else [function.body]
    for node in (node for root in body for node in iter_subtree_nodes(root)):
        if isinstance(node, A.FunctionCallNode):
            operands = node.arguments or []
        else:
            operands = [_operand(node)]
        if any(
            _changed_place(operand, pointers)[0] is not None for operand in operands
        ):
            return True
    return False


def _operand(node):
    """The operand of ``node`` that has to be a variable, for every node but a call."""
    if isinstance(node, A.AssignmentNode):
        return node.target
    if isinstance(node, A.UnaryOpNode) and (
        node.operator in _STEPS or node.operator == "&"
    ):
        return node.operand
    if isinstance(node, A.VariableNode) and isinstance(node.var_type, A.ReferenceType):
        return node.initial_value
    return None


class _Places(StatementSplitter):
    """Splits the statements that use an assignment as a variable, and then what is left in expressions."""

    def __init__(self, program, pointers):
        super().__init__(program)
        self.pointers = pointers
        self.changed = 0
        self.references = {}
        for function in iter_functions(program):
            key = (function.name, len(function.parameters or []))
            positions = self.references.setdefault(key, set())
            for position, parameter in enumerate(function.parameters or []):
                reference = argument_reference(parameter)
                if (
                    reference is not None
                    and reference.writes
                    and not isinstance(parameter.param_type, A.PointerType)
                ):
                    positions.add(position)

    def _use(self, node):
        """The first change whose variable ``node`` uses, and the node that has it as a child."""
        if isinstance(node, A.FunctionCallNode):
            arguments = node.arguments or []
            positions = self.references.get((call_name(node), len(arguments)), ())
            operands = [arguments[position] for position in sorted(positions)]
        else:
            operands = [_operand(node)]
        for operand in operands:
            change, parent = _changed_place(operand, self.pointers)
            if change is not None:
                return change, parent or node
        return None, None

    def parts(self, statement):
        """The change, and the statement with the variable in its place, when the statement is or holds the use."""
        node = getattr(statement, "expression", None) or statement
        change, parent = self._use(node)
        if change is None and type(node) in _WITH_VALUES:
            # `next = advance(++index);`
            node = getattr(node, _WITH_VALUES[type(node)], None)
            change, parent = (None, None) if node is None else self._use(node)
        # The arguments of a call and the operands of an assignment have no order (C++14 [expr.call]/8), but an effect
        # among them must not move behind the change.
        if change is None or not self._is_alone(node, change):
            return None
        place, stored = self._place(change)
        if place is None:
            return None
        set_child(parent, *child_slot(parent, change), clone(place))
        self.changed += 1
        written = [*stored, expression_statement(change), statement]
        return [part for entry in written for part in self.parts(entry) or [entry]]

    def _is_alone(self, node, change):
        """Whether nothing else that ``node`` evaluates has an effect."""
        if node is change:
            return True
        if isinstance(node, A.FunctionCallNode):
            children = node.arguments or []
        else:
            children = [
                get_child(node, field, key) for field, key in child_slot_list(node)
            ]
        return all(
            not isinstance(child, A.ExpressionNode)
            or is_pure(child)
            or (
                any(inner is change for inner in iter_subtree_nodes(child))
                and self._is_alone(child, change)
            )
            for child in children
        )

    def _place(self, change):
        """The variable that ``change`` writes, in a form that can be repeated, and the declarations it needs."""
        place = (
            change.target if isinstance(change, A.AssignmentNode) else change.operand
        )
        inner, _parent = _changed_place(place, self.pointers)
        if inner is not None:
            # `((a += b) *= c) -= d`: the variable is `a`, which the innermost change designates.
            place, stored = self._place(inner)
            return place, stored
        stored = []
        node = place
        changing = _names_with_effects(change)
        while node is not None and not isinstance(node, A.IdentifierNode):
            if isinstance(node, A.ArrayAccessNode) and not (
                is_pure(node.index_expr)
                and changing.isdisjoint(_names(node.index_expr))
            ):
                index = self.local(
                    "place_index", _int(), call("int", [node.index_expr])
                )
                stored.insert(0, index)
                set_child(node, "index_expr", None, A.IdentifierNode(index.name))
            following = accessed_object(node)
            if following is None:
                return (place, stored) if is_pure(node) else (None, stored)
            node = following
        return (None if node is None else place), stored

    def within_expressions(self, function):
        """Write what no statement can be split for as ``(change, use)``."""
        body = function.body if isinstance(function.body, list) else [function.body]
        for root in body:
            self._within(root)

    def _within(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            self._within(child)
            if isinstance(child, A.VariableNode):
                continue
            change, parent = self._use(child)
            if change is None:
                continue
            place = _repeatable_place(change, self.pointers)
            if place is None:
                continue
            set_child(parent, *child_slot(parent, change), clone(place))
            self.changed += 1
            sequence = A.CommaExpressionNode([change, child])
            sequence.source_location = getattr(child, "source_location", None)
            set_child(node, field, key, sequence)


def _repeatable_place(change, pointers):
    place = change.target if isinstance(change, A.AssignmentNode) else change.operand
    inner, _parent = _changed_place(place, pointers)
    if inner is not None:
        return _repeatable_place(inner, pointers)
    if not is_pure(place) or not _names_with_effects(change).isdisjoint(_names(place)):
        return None
    return place


def _int():
    return A.PrimitiveType("int")


def _names(node):
    return {
        inner.name
        for inner in iter_subtree_nodes(node)
        if isinstance(inner, A.IdentifierNode)
    }


def _names_with_effects(change):
    """The names in the value of ``change`` when evaluating it can change them."""
    value = getattr(change, "value", None)
    return set() if value is None or is_pure(value) else _names(value)
