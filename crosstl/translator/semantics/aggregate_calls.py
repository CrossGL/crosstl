"""Function results that are arrays or structures, stored in a local where a target needs them several times.

GLSL compares two arrays or structures with ``==`` whatever their expressions are, builds a structure around an array that
a function returns, and chooses one of two arrays with ``?:`` (GLSL 4.60 sections 5.9, 5.4.3 and 5.9). It also copies an
array out of a structure that a function returns, ``a = f(x).values``. Other targets write these out for each member or
element, so the call would run once for each of them. They refused such a program.

:func:`store_aggregate_calls` gives such a call a local of its own in front of the statement: an operand of ``==`` or
``!=``, for Metal and HLSL a member of a structure constructor, for Metal a branch of ``?:``, and for the targets that
cannot assign an array the call that a whole array is read from.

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
from .hub_types import (
    call_name,
    element_type_node,
    is_pure_callee,
    iter_functions,
    type_from_node,
)
from .rewrite import (
    child_slots,
    child_values,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import program_stages
from .struct_scalar_splats import struct_member_types

__all__ = ["store_aggregate_calls"]

_MEMBER_TARGETS = frozenset({"metal", "directx", "hlsl"})
_CHOICE_TARGETS = frozenset({"metal"})
_LIST_TARGETS = frozenset({"slang"})
# Targets that copy an array element by element.
_COPY_TARGETS = frozenset({"metal", "cuda", "hip", "opencl"})
_ACCESSES = (A.MemberAccessNode, A.ArrayAccessNode)


def store_aggregate_calls(program, target) -> int:
    """Store the aggregates that calls return where ``target`` reads them repeatedly; returns how many."""
    target = target.lower()
    if target in NATIVE_AGGREGATE_EQUALITY:
        return 0
    functions = list(iter_functions(program))
    candidates = functions
    if target not in _COPY_TARGETS and not (
        target in _MEMBER_TARGETS
        and any(
            isinstance(getattr(f, "return_type", None), A.ArrayType) for f in functions
        )
    ):
        candidates = [f for f in functions if _can_repeat_call(f, target)]
        if not candidates:
            return 0
    storer = _CallStorer(program, target, functions)
    for function in candidates:
        storer.types, storer.own = _variable_types(storer.shared_types, function)
        storer.body(function, "body")
    return storer.count


def _can_repeat_call(function, target):
    """Outside array copies and array members, only equality and array choices can repeat a call."""
    body = getattr(function, "body", None)
    if body is not None and not isinstance(body, A.ASTNode):
        return True
    choices = target in _CHOICE_TARGETS or target in _LIST_TARGETS
    for node in iter_subtree_nodes(body):
        equality = isinstance(node, A.BinaryOpNode) and node.op in ("==", "!=")
        if equality or (choices and isinstance(node, A.TernaryOpNode)):
            # _is_repeated_operand can only store a call that is itself an
            # operand. Nested comparisons are visited in their own turn.
            if any(
                isinstance(child, A.FunctionCallNode) for child in child_values(node)
            ):
                return True
    return False


class _CallStorer(StatementHoister):
    def __init__(self, program, target, functions):
        super().__init__(program, target)
        self.shared_types = _shared_types(program)
        self.pure = (
            _functions_without_effects(functions, self.structs, set(self.shared_types))
            | self.structs
        )
        # The variables of the current function that only it can change, those the statement has read so far, and
        # whether it has read anything else.
        self.own, self.read, self.evaluated = set(), set(), False
        self.types = {}
        self.members = {
            name: dict(members)
            for name, members in struct_member_types(program).items()
        }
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
            self._store_source(owner, value, hoisted, slot, effects)
            self._walk(value, hoisted, slot, effects)

    def _walk(self, node, hoisted, slot, effects):
        if (
            isinstance(node, A.AssignmentNode)
            and not is_pure(node.target)
            and self._is_independent(node.target, node.value)
        ):
            self._store_source(node, node.target, hoisted, slot, effects)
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
            self._store_source(node, child, hoisted, child_slot, effects)
            self._walk(child, hoisted, child_slot, effects)
        if isinstance(node, A.IdentifierNode):
            if node.name in self.own:
                self.read.add(node.name)
            else:
                self.evaluated = True
        if self._acts(node):
            effects[0] = self.evaluated = True

    def _store_source(self, node, child, hoisted, slot, effects):
        """Store what a copy of the array that ``child``, an operand of ``node``, names would evaluate for each element.

        That is the call in ``f(x).values`` and an index with effects, as in ``rows[i++]``.
        """
        if self.target not in _COPY_TARGETS or (
            isinstance(node, _ACCESSES) and child is getattr(node, _base_field(node))
        ):
            return
        path = [child]
        while isinstance(path[-1], _ACCESSES):
            path.append(getattr(path[-1], _base_field(path[-1])))
        root = path.pop()
        path.reverse()
        if not path or not isinstance(self._path_type(root, path), A.ArrayType):
            return
        places = [(path[0], _base_field(path[0]))] if call_name(root) else []
        places += [
            (access, "index_expr")
            for access in path
            if isinstance(access, A.ArrayAccessNode) and not is_pure(access.index_expr)
        ]
        for access, field in places:
            value = getattr(access, field)
            if not self._may_move(value, slot, effects):
                return
            before = effects[0], set(self.read), self.evaluated
            self._walk(value, hoisted, slot, effects)
            stored = self._stored(value, hoisted)
            set_child(access, field, None, stored)
            self.own = self.own | {stored.name}
            effects[0], self.read, self.evaluated = before

    def _path_type(self, root, path):
        """The type of the last access in ``path``, whose first one reads ``root``, or ``None``."""
        held = self.results.get(call_name(root))
        if isinstance(root, A.IdentifierNode):
            held = self.types.get(root.name, self.shared_types.get(root.name))
        for access in path:
            if isinstance(access, A.MemberAccessNode):
                members = self.members.get(getattr(held, "name", None), {})
                held = members.get(access.member)
            else:
                held = element_type_node(held)
        return held

    def _is_independent(self, target, value):
        """Whether the effects in the place ``target`` may come before ``value`` is computed."""
        changed = set()
        for node in iter_subtree_nodes(target):
            if self._acts(node):
                place = getattr(node, "operand", getattr(node, "target", None))
                if isinstance(node, A.FunctionCallNode) or root_name(place) is None:
                    return False
                changed.add(root_name(place))
        return (
            changed <= self.own
            and self._is_harmless(value)
            and not any(
                isinstance(node, A.IdentifierNode) and node.name in changed
                for node in iter_subtree_nodes(value)
            )
        )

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

    def _index_type(self, node):
        """Keep a known integer index type when copying an array requires a temporary."""
        if isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"):
            held = self._path_type(node.operand, ())
        elif call_name(node) in ("uint", "int"):
            held = A.PrimitiveType(call_name(node))
        elif isinstance(node, A.CastNode):
            held = node.target_type
        elif isinstance(node, A.ConstructorNode):
            held = node.constructor_type
        else:
            held = None
        if isinstance(held, (A.PrimitiveType, A.NamedType)):
            value = type_from_node(held)
            if value and value.kind in ("i", "u") and value.lanes == 1:
                return held
        # An ambiguous declaration (including a shadowed name) has no known type.
        return A.PrimitiveType("int")

    def _stored(self, node, hoisted):
        name = self._fresh_name("cgl_result")
        held = self._result_type(node) or self._index_type(node)
        local = A.VariableNode(name, clone(held), node)
        local.source_location = getattr(node, "source_location", None)
        hoisted.append(local)
        self.count += 1
        return A.IdentifierNode(name)


def _base_field(access):
    return "object_expr" if isinstance(access, A.MemberAccessNode) else "array_expr"


def _shared_types(program):
    """Global and stage declarations stay the same as we insert temporaries into function bodies."""
    types = {}

    def record(variables):
        for variable in variables or ():
            name = getattr(variable, "name", None)
            types[name] = None if name in types else getattr(variable, "var_type", None)

    record(program.global_variables)
    for stage in program_stages(program):
        record(stage.local_variables)
    return types


def _variable_types(shared, function):
    """The function's declarations and the names it alone can change.

    A repeated declaration has no unambiguous type. Keep its local entry even when
    the type is unknown so a lookup cannot fall back to a hidden shared variable.
    """
    types = {}
    own, indirect = set(), set()

    def record(name, held, local):
        types[name] = None if name in types or name in shared else held
        if local:
            if _is_indirect(held):
                indirect.add(name)
            else:
                own.add(name)

    for parameter in function.parameters or ():
        record(
            parameter.name,
            parameter.param_type,
            not set(parameter.qualifiers) - {"in", "const"},
        )
    if function.body is not None:
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.VariableNode):
                record(node.name, node.var_type, not node.qualifiers)
    return types, own - indirect


def _functions_without_effects(functions, structs, shared):
    """Names of the functions that change nothing but their own variables."""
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
