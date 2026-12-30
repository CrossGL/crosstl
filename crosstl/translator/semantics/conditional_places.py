"""Writes to the variable that a conditional chooses.

In C++ a conditional between two variables is itself a variable (C++14 [expr.cond]), which a statement can change and a
reference can name::

    (left ? low : high) = middle;        (axis == 0 ? box.x : box.y) += step;        grow(left ? low : high);

In GLSL, HLSL, WGSL, Slang and SPIR-V it is a value (GLSL 4.60 section 5.9), so the write had no destination or went to
a copy. :func:`write_to_chosen_places` makes the choice first and writes in each branch::

    if (left) { low = middle; } else { high = middle; }

Inside an expression the branches stay a conditional, ``left ? (low = middle) : (high = middle)``. Only the chosen
branch runs, so the operands that it repeats are still evaluated once.

HLSL has no conditional between structures or arrays (DXC accepts numeric operands only), and neither does WGSL
``select``. A member or an element that is read from one is read in both branches there, ``left ? low.x : high.x``. In
HLSL a call inside a larger expression that is given one is a call in both, ``1 + (left ? size(low) : size(high))``.

A texture, sampler or image that a conditional chooses is no value in any of these languages. The call that uses it is
made in both branches, ``first ? texelFetch(a, p, 0) : texelFetch(b, p, 0)``. In a fragment shader both are evaluated,
``select(texture(b, uv), texture(a, uv), first)``, because the derivatives of ``uv`` need the four neighbouring pixels
to make the same call.
"""

from __future__ import annotations

from .. import ast as A
from .chosen_samples import ChosenSamples
from .constant_buffers import constant_buffer_element
from .hub_types import call_name, iter_functions
from .opaque_structs import _is_opaque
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
from .scoped_walk import ScopedWalker
from .statement_split import StatementSplitter, expression_statement

__all__ = ["accessed_object", "child_slot", "write_to_chosen_places"]

# C++ has these conditionals, and CrossGL text keeps what the source says.
_KEEPING = frozenset({"", "cgl", "crossgl", "metal", "cuda", "hip"})
_HLSL = frozenset({"directx", "hlsl"})
_NUMERIC_ONLY = _HLSL | {"wgsl"}
_CHANGING = frozenset({"++", "--", "&"})
# HLSL output stores a structure that these are given, or that a call they are given is, in a variable by itself.
_WHOLE_VALUES = (
    A.AssignmentNode,
    A.ExpressionStatementNode,
    A.ReturnNode,
    A.VariableNode,
)
# The operand of each kind of access that designates the object, whose part the access is.
_OBJECTS = {
    A.ArrayAccessNode: "array_expr",
    A.MemberAccessNode: "object_expr",
    A.SwizzleNode: "vector_expr",
    A.PointerAccessNode: "pointer_expr",
}


def write_to_chosen_places(program, target) -> int:
    """Write in each branch of the conditionals that ``program`` writes to, in place; returns how many it changed."""
    target = str(target or "").lower()
    if target in _KEEPING or not isinstance(program, A.ShaderNode):
        return 0
    functions = {
        id(function): function
        for function in iter_functions(program)
        if function.body is not None and _chooses_objects(function)
    }
    if not functions:
        return 0
    places = _Places(program, functions, target)
    places.run_program()
    if places.chosen:
        _Branches(program, places.chosen).run()
    return len(places.chosen)


def accessed_object(node):
    """The expression whose object, or a part of it, ``node`` designates, or ``None`` for an object of its own."""
    field = _OBJECTS.get(type(node))
    if field is not None:
        return getattr(node, field)
    if isinstance(node, A.UnaryOpNode) and node.operator == "*":
        return node.operand
    return None


def _as_object(node):
    """``node``, with the element that it designates a part of written ``buffer[index]`` and not as its value."""
    if isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_load":
        return A.ArrayAccessNode(*node.arguments)
    parent, inner = None, node
    while inner is not None and not isinstance(inner, A.FunctionCallNode):
        parent, inner = inner, accessed_object(inner)
    if inner is not None and parent is not None:
        element = _as_object(inner)
        if element is not inner:
            set_child(parent, *child_slot(parent, inner), element)
    return node


def child_slot(parent, child):
    """The field and the key under which ``parent`` holds ``child``."""
    return next(
        (field, key)
        for field, key in child_slot_list(parent)
        if get_child(parent, field, key) is child
    )


def _chosen_object(node):
    """The conditional that ``node`` designates a part of, and the access that contains it, if there is one."""
    parent = None
    while node is not None and not isinstance(node, A.TernaryOpNode):
        parent, node = node, accessed_object(node)
    return node, parent


def _chooses_objects(function):
    """Whether ``function`` has a conditional where an object is accessed, changed or passed."""
    body = function.body if isinstance(function.body, list) else [function.body]
    for node in (node for root in body for node in iter_subtree_nodes(root)):
        if isinstance(node, A.FunctionCallNode):
            operands = node.arguments or []
        elif isinstance(node, A.AssignmentNode):
            operands = [node.target]
        elif isinstance(node, A.UnaryOpNode):
            operands = [node.operand]
        else:
            operands = [accessed_object(node)]
        if any(_chosen_object(operand)[0] is not None for operand in operands):
            return True
    return False


class _Places(ScopedWalker):
    """Moves conditionals out of what they choose the object of."""

    infers_locals = True

    def __init__(self, program, functions, target):
        super().__init__(program)
        self.numeric_only = target in _NUMERIC_ONLY
        self.splits_calls = target in _HLSL
        self.functions = functions
        self.chosen = {}  # The conditionals that this pass writes, by their id.
        self.program = program
        self.target = target
        self.function = None
        self.samples = None
        self.references = {}
        for function in iter_functions(program):
            key = (function.name, len(function.parameters or []))
            positions = self.references.setdefault(key, {})
            for position, parameter in enumerate(function.parameters or []):
                reference = argument_reference(parameter)
                # :mod:`.chosen_locals` gathers what a chosen pointer can point at.
                if reference is not None and not isinstance(
                    parameter.param_type, A.PointerType
                ):
                    positions[position] = reference.writes or positions.get(position)

    def run(self, function, stage):
        if id(function) in self.functions:
            self.function = function
            super().run(function, stage)

    def visit(self, node):
        nested = not isinstance(node, _WHOLE_VALUES)
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            written = self._written(child, nested)
            if written is not child:
                set_child(node, field, key, written)

    visit_declaration = visit

    def _written(self, node, nested):
        """``node``, or the conditional between its two forms when it changes or reads what a conditional chooses."""
        for operand in self._operands(node, nested):
            conditional, parent = _chosen_object(operand)
            if conditional is not None:
                return self._branches(node, conditional, parent or node, nested)
        return node

    def _operands(self, node, nested):
        """The operands of ``node``, ``nested`` in a larger expression or not, that have to designate an object."""
        if isinstance(node, A.AssignmentNode):
            return [node.target]
        if isinstance(node, A.UnaryOpNode) and node.operator in _CHANGING:
            return [node.operand]
        if isinstance(node, A.FunctionCallNode):
            arguments = self._reference_arguments(node)
            arguments += filter(self._chooses_resource, node.arguments or [])
            if self.splits_calls and nested:
                arguments += filter(self._chooses_aggregate, node.arguments or [])
            return arguments
        if self.numeric_only and self._chooses_aggregate(accessed_object(node)):
            return [accessed_object(node)]
        return []

    def _reference_arguments(self, node):
        arguments = node.arguments or []
        positions = self.references.get((call_name(node), len(arguments)), {})
        # A copy of what a ``const`` reference names differs from it only when another argument changes the original.
        return [
            arguments[position]
            for position, writes in positions.items()
            if writes
            or not all(
                is_pure(argument)
                for other, argument in enumerate(arguments)
                if other != position
            )
        ]

    def _chooses_aggregate(self, node):
        """Whether ``node`` is a conditional between structures or arrays."""
        if not isinstance(node, A.TernaryOpNode):
            return False
        for arm in (node.true_expr, node.false_expr):
            if isinstance(arm, A.TernaryOpNode):
                return self._chooses_aggregate(arm)
            declared = self.scope.node_type(arm)
            while isinstance(declared, A.ReferenceType):
                declared = declared.referenced_type
            declared = constant_buffer_element(declared) or declared
            if isinstance(declared, A.ArrayType):
                return True
            if getattr(declared, "name", None) in self.scope.structs:
                return True
        return False

    def _chooses_resource(self, node):
        """Whether ``node`` is, or is an element of, a conditional between resources or arrays of them."""
        conditional, _parent = _chosen_object(node)
        while isinstance(conditional, A.TernaryOpNode):
            conditional = conditional.true_expr
        declared = None if conditional is None else self.scope.node_type(conditional)
        while isinstance(declared, (A.ReferenceType, A.ArrayType)):
            declared = (
                declared.element_type
                if isinstance(declared, A.ArrayType)
                else declared.referenced_type
            )
        return declared is not None and _is_opaque(declared)

    def _branches(self, node, conditional, parent, nested):
        """``node`` with ``conditional``, a child of ``parent``, replaced by the branch that its condition chooses."""
        slot = child_slot(parent, conditional)
        arms = []
        for arm in (conditional.true_expr, conditional.false_expr):
            set_child(parent, *slot, _as_object(arm))
            arms.append(self._written(clone(node), nested))
        chosen = A.TernaryOpNode(conditional.condition, *arms)
        self.chosen[id(chosen)] = chosen
        if isinstance(node, A.FunctionCallNode) and self._chooses_resource(conditional):
            if self.samples is None:
                self.samples = ChosenSamples(self.program, self.target)
            if self.samples.needs_both(
                self.function, call_name(node), conditional.condition, arms
            ):
                chosen = call("select", [*reversed(arms), conditional.condition])
        chosen.source_location = getattr(node, "source_location", None)
        return chosen


class _Branches(StatementSplitter):
    """Writes the conditionals that are whole statements as ``if`` statements."""

    def __init__(self, program, chosen):
        super().__init__(program)
        self.chosen = chosen

    def parts(self, statement):
        expression = getattr(statement, "expression", statement)
        if id(expression) not in self.chosen:
            return None
        return [
            A.IfNode(
                expression.condition,
                self._branch(expression.true_expr),
                self._branch(expression.false_expr),
            )
        ]

    def _branch(self, expression):
        statement = expression_statement(expression)
        return A.BlockNode(self.parts(statement) or [statement])
