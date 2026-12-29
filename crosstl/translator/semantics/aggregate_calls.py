"""Function results that are arrays or structures, stored in a local where a target needs them several times.

GLSL compares two arrays or structures with ``==`` whatever their expressions are, builds a structure around an array that
a function returns, and chooses one of two arrays with ``?:`` (GLSL 4.60 sections 5.9, 5.4.3 and 5.9). Other targets
write these out for each member or element, so the call would run once for each of them. They refused such a program.

:func:`store_aggregate_calls` gives such a call a local of its own in front of the statement: an operand of ``==`` or
``!=``, for Metal and HLSL a member of a structure constructor, and for Metal a branch of ``?:``.

The call moves to the start of its statement. A function without effects can always be moved, unless something in front of it
changes what it reads. One with effects can be moved only if the statement evaluates nothing before it and evaluates it
in any case. A call in the header of a loop runs once for each iteration and stays. What stays is refused later, as before.
"""

from __future__ import annotations

from .. import ast as A
from .aggregate_equality import NATIVE_AGGREGATE_EQUALITY
from .array_values import (
    StatementHoister,
    array_constructor_dimensions,
    has_own_effects,
    is_conditional_operand,
    type_from_spelling,
)
from .compound_values import root_name
from .hub_types import call_name, is_pure_callee, iter_functions
from .rewrite import (
    child_slots,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import program_stages

__all__ = ["store_aggregate_calls"]

_MEMBER_TARGETS = frozenset({"metal", "directx", "hlsl"})
_CHOICE_TARGETS = frozenset({"metal"})
_LIST_TARGETS = frozenset({"slang"})


def store_aggregate_calls(program, target) -> int:
    """Store the aggregates that calls return where ``target`` reads them repeatedly; returns how many."""
    target = target.lower()
    if target in NATIVE_AGGREGATE_EQUALITY:
        return 0
    functions = list(iter_functions(program))
    storer = _CallStorer(program, target, functions)
    for function in functions:
        storer.own = _own_variables(function)
        storer.body(function, "body")
    return storer.count


class _CallStorer(StatementHoister):
    def __init__(self, program, target, functions):
        super().__init__(program, target)
        self.pure = (
            _functions_without_effects(program, functions, self.structs) | self.structs
        )
        # The variables of the current function that only it can change, those the statement has read so far, and
        # whether it has read anything else.
        self.own, self.read, self.evaluated = set(), set(), False
        results = {}
        for function in functions:
            results.setdefault(function.name, []).append(
                getattr(function, "return_type", None)
            )
        # The type of each function whose result is an array or a structure, whichever overload is meant.
        self.results = {
            name: types[0]
            for name, types in results.items()
            if len({repr(result) for result in types}) == 1
            and self._is_aggregate_type(types[0])
        }

    def _is_aggregate_type(self, result):
        return isinstance(result, A.ArrayType) or (
            getattr(result, "name", None) in self.structs
        )

    # An array constructor keeps its form here; ``hoist_array_constructors`` comes later.
    def _filled(self, statement):
        return statement

    def _declare(self, variable):
        pass

    def statement(self, node):
        self.read, self.evaluated = set(), False
        return super().statement(node)

    def expression(self, owner, field, hoisted, slot, effects):
        value = owner[field] if isinstance(owner, list) else getattr(owner, field, None)
        if isinstance(value, A.ASTNode):
            self._walk(value, hoisted, slot, effects)

    def _walk(self, node, hoisted, slot, effects):
        if isinstance(node, A.AssignmentNode) and is_pure(node.target):
            # The value is computed before the store, whatever the place is.
            before = set(self.read), self.evaluated
            self._walk(node.target, hoisted, slot, effects)
            self.read, self.evaluated = before
            slots = [("value", None)]
        else:
            slots = [place for place in child_slots(node) if place[0] != "function"]
        for field, key in slots:
            child = get_child(node, field, key)
            child_slot = slot
            if is_conditional_operand(node, field):
                child_slot = type(slot)(slot.repeated, True)
            if self._is_repeated_operand(node, child) and self._may_move(
                child, child_slot, effects
            ):
                before = effects[0], set(self.read), self.evaluated
                self._walk(child, hoisted, child_slot, effects)
                set_child(node, field, key, self._stored(child, hoisted))
                # What moves keeps its order, so only what stays behind counts for the next one.
                effects[0], self.read, self.evaluated = before
                continue
            self._walk(child, hoisted, child_slot, effects)
        if isinstance(node, A.IdentifierNode):
            if node.name in self.own:
                self.read.add(node.name)
            else:
                self.evaluated = True
        if self._acts(node):
            effects[0] = self.evaluated = True

    def _acts(self, node):
        if (
            isinstance(node, A.FunctionCallNode)
            and self._result_type(node) is not None
            and call_name(node) not in self.results
        ):
            return False
        return has_own_effects(node) and call_name(node) not in self.pure

    def _is_repeated_operand(self, node, child):
        """Whether the target writes the operand ``child`` of ``node`` once for each of its members."""
        if not isinstance(child, A.FunctionCallNode):
            return False
        result = self._result_type(child)
        if result is None:
            return False
        if isinstance(node, A.BinaryOpNode):
            return node.op in ("==", "!=")
        if not isinstance(result, A.ArrayType):
            return False
        called = call_name(child) in self.results
        if isinstance(node, A.TernaryOpNode):
            # Slang chooses between two arrays, but has no expression that builds one.
            return self.target in (_CHOICE_TARGETS if called else _LIST_TARGETS)
        if not called:
            return False
        return self.target in _MEMBER_TARGETS and (
            isinstance(node, A.ConstructorNode)
            or (
                isinstance(node, A.FunctionCallNode) and call_name(node) in self.structs
            )
        )

    def _result_type(self, node):
        """The type of the array or structure that ``node`` calls for or constructs, or ``None``."""
        name = call_name(node)
        if name in self.structs:
            return A.NamedType(name)
        shape = array_constructor_dimensions(node)
        if shape is None:
            return self.results.get(name)
        size = shape[1]
        if not isinstance(size, int):
            size = self.constant_sizes.get(size)
        if size is None:
            return None
        return A.ArrayType(
            type_from_spelling(shape[0]), A.LiteralNode(size, A.PrimitiveType("int"))
        )

    def _may_move(self, node, slot, effects):
        if slot.repeated or effects[0]:
            return False
        if self._is_harmless(node):
            return True
        return not (slot.conditional or self.evaluated) and not any(
            isinstance(inner, A.IdentifierNode) and inner.name in self.read
            for inner in iter_subtree_nodes(node)
        )

    def _is_harmless(self, node):
        if isinstance(node, A.FunctionCallNode) and (
            array_constructor_dimensions(node) or call_name(node) in self.pure
        ):
            return all(map(self._is_harmless, node.arguments or []))
        if isinstance(node, A.ArrayLiteralNode):
            return all(map(self._is_harmless, node.elements or []))
        return is_pure(node, self.pure)

    def _stored(self, node, hoisted):
        name = self._fresh_name("cgl_result")
        local = A.VariableNode(name, clone(self._result_type(node)), node)
        local.source_location = getattr(node, "source_location", None)
        hoisted.append(local)
        self.count += 1
        return A.IdentifierNode(name)


def _own_variables(function):
    """The variables of ``function`` that nothing outside of it can change, unless it is given them."""
    declared = [
        (parameter.name, parameter.param_type)
        for parameter in function.parameters or []
        if not set(parameter.qualifiers) - {"in", "const"}
    ]
    if function.body is not None:
        declared += [
            (node.name, node.var_type)
            for node in iter_subtree_nodes(function.body)
            if isinstance(node, A.VariableNode) and not node.qualifiers
        ]
    names = {name for name, _ in declared}
    return names - {name for name, held in declared if _is_indirect(held)}


def _functions_without_effects(program, functions, structs):
    """Names of the functions that change nothing but their own variables."""
    variables = list(program.global_variables or [])
    for stage in program_stages(program):
        variables.extend(stage.local_variables or [])
    shared = {getattr(variable, "name", None) for variable in variables}
    calls = {}
    for function in functions:
        called = _calls_without_effects(function, structs, shared)
        known = calls.setdefault(function.name, set())
        calls[function.name] = None if None in (called, known) else known | called
    names = {name for name, called in calls.items() if called is not None}
    while True:
        known = {name for name in names if calls[name] <= names}
        if known == names:
            return frozenset(names)
        names = known


def _calls_without_effects(function, structs, shared):
    """The functions ``function`` calls, or ``None`` where it may change something outside or end the invocation."""
    if function.body is None:
        return None
    own, called = set(), set()
    for parameter in function.parameters or []:
        if set(parameter.qualifiers) - {"in", "const"} or _is_indirect(
            parameter.param_type
        ):
            return None
        own.add(parameter.name)
    nodes = list(iter_subtree_nodes(function.body))
    for node in nodes:
        if isinstance(node, A.VariableNode):
            if node.qualifiers or _is_indirect(node.var_type):
                return None
            own.add(node.name)
    # A local that hides a global would make a write to the global look like one to the local.
    own -= shared
    for node in nodes:
        if isinstance(node, A.IdentifierNode) and node.name == "discard":
            return None
        if isinstance(node, A.AssignmentNode) and root_name(node.target) not in own:
            return None
        if (
            isinstance(node, A.UnaryOpNode)
            and node.op in ("++", "--")
            and root_name(node.operand) not in own
        ):
            return None
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            constructs = name in structs or array_constructor_dimensions(node)
            if not constructs and not is_pure_callee(name):
                called.add(name)
    return called


def _is_indirect(declared):
    return isinstance(declared, (A.PointerType, A.ReferenceType))
