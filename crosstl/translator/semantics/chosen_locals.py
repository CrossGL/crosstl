"""Pointers that choose between local variables, or point at none.

A C kernel swaps two local arrays by their pointers, starts a pointer as null, and passes null for a result it does not
need. The targets without pointers keep a pointer to a local variable as an index into that variable, so one that points
into several, or into none, had no form.

:func:`gather_chosen_locals` declares the variables that one pointer may point into as one array, whose index the
pointer is. A null pointer is the index -1:

.. code-block:: c

    float a[4] = {1, 2, 3, 4}, b[4];              float a_b[8];
    float *now = a, *next = b;                    a_b[0] = 1; ... a_b[3] = 4;
    ...                                           int now_at = 0, next_at = 4;
    next[j] = now[j];                             a_b[next_at + j] = a_b[now_at + j];
    float* t = now; now = next; next = t;         int t_at = now_at; now_at = next_at; next_at = t_at;

A helper that such a pointer is passed to is written again with the array and the index in place of the parameter, and
one that gets null with neither:

.. code-block:: c

    float last(float* v, float* count) {          float last_1(inout float v_in[8], int v_at) {
        if (count) *count = 4;                        if (false) ...
        return v[3]; }                                return v_in[v_at + 3]; }
    last(now, nullptr);                           last_1(a_b, now_at);

A program that uses such a pointer in another way keeps it, for the generators to refuse.
"""

from __future__ import annotations

import copy
from itertools import pairwise
from typing import NamedTuple

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    declared_pointer_space,
    function_body_nodes,
    program_function_nodes,
)
from .declaration_scopes import FreshNames, ScopedRenamer, _repeats, read_names
from .hub_types import call_name, iter_structs
from .memory_places import (
    _WORKGROUP,
    TypeTable,
    array_elements,
    is_null_pointer,
    literal_int,
    pointee_type,
    pointer_array,
)
from .returned_pointers import TARGETS
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .scoped_walk import program_stages

__all__ = ["gather_chosen_locals"]

_NULL, _OTHER = "<null>", "<other>"  # Not names that a program can declare.
_OWN_QUALIFIERS = frozenset({"const", "thread", "private"})
_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})
_CONDITIONS = (A.IfNode, A.WhileNode, A.DoWhileNode, A.ForNode, A.TernaryOpNode)
# A larger array is copied from its initializer in a loop.
_COPIED_ONE_BY_ONE = 8


class _Unwritable(Exception):
    """A pointer or a variable that it may point into is used in a way that has no form."""


def gather_chosen_locals(program, target) -> None:
    """Write the pointers of ``program`` that point into one of several local variables, or may be null."""
    if str(target or "").lower() in TARGETS and isinstance(program, A.ShaderNode):
        _Program(program, target).lower()


def _integer(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _boolean(value):
    return A.LiteralNode(value, A.PrimitiveType("bool"))


def _sum(left, right, operator="+"):
    """``left + right``, two ``int`` expressions."""
    first, second = literal_int(left), literal_int(right)
    if first is not None and second is not None:
        return _integer(first + second if operator == "+" else first - second)
    if second == 0:
        return left
    if first == 0 and operator == "+":
        return right
    return A.BinaryOpNode(left, operator, right)


def _as_int(index):
    if literal_int(index) is not None:
        return _integer(literal_int(index))
    return call("int", [index])


def _is_address(node):
    return isinstance(node, A.UnaryOpNode) and node.operator == "&"


def _is_step(node):
    return isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--")


class _Function:
    """The local variables and pointers of ``function``, and what each pointer is given.

    Without ``workgroup``, variables in workgroup memory are left out: :mod:`.memory_pointers` writes the pointers into
    them.
    """

    def __init__(self, function, workgroup=True):
        self.function = function
        self.pointers, self.variables, self.given = {}, {}, {}
        self.arrays = set()  # The pointers that are arrays of pointers.
        self.parameters = {
            parameter.name: pointee_type(parameter, "param_type")
            for parameter in function.parameters or []
        }
        # The pointer parameters that are declared for memory no local variable is in. Null alone makes none private.
        self.shared = {
            parameter.name
            for parameter in function.parameters or []
            if declared_pointer_space(parameter) not in (None, "thread")
        }
        # The pointer parameters that are passed by reference.
        self.outward = {
            parameter.name
            for parameter in function.parameters or []
            if self.parameters[parameter.name] is not None
            and {"inout", "out"} & set(parameter.qualifiers or [])
        }
        self.nodes = list(function_body_nodes(function))
        for node in self.nodes:
            if isinstance(node, A.VariableNode):
                pointee = pointee_type(node, "var_type")
                if pointer_array(node) is not None:
                    self._add_array(node)
                elif pointee is None:
                    qualifiers = {str(name).lower() for name in node.qualifiers or []}
                    if workgroup or not _WORKGROUP & qualifiers:
                        self.variables[node.name] = node
                else:
                    self.pointers[node.name] = pointee
                    self.given.setdefault(node.name, [])
                    if node.initial_value is not None:
                        self.given[node.name].append(node.initial_value)
        # The pointer parameters that the function points elsewhere, and the local pointers that it gives a value after
        # their declaration.
        self.moved, self.assigned = set(), set()
        for node in self.nodes:
            if isinstance(node, A.AssignmentNode) and node.operator == "=":
                self.give(node.target, node.value)
        self.calls = [
            node for node in self.nodes if isinstance(node, A.FunctionCallNode)
        ]
        if self.assigned:
            self._forget_overwritten()

    def _forget_overwritten(self):
        """After inlining, ``T* p = &a; p = &b.x;`` needs only the address of the member.

        Only drop a plain address that the next statement replaces unconditionally.
        A branch, an intervening use, a subscript or a dereference may observe the old pointer.
        """
        for block in self.nodes:
            if not isinstance(block, A.BlockNode):
                continue
            for local, stmt in pairwise(block.statements or ()):
                if not (
                    isinstance(local, A.VariableNode)
                    and local.name in self.assigned
                    and pointee_type(local, "var_type") is not None
                    and not set(local.qualifiers or ()) - _OWN_QUALIFIERS
                    and _is_address(local.initial_value)
                    and isinstance(local.initial_value.operand, A.IdentifierNode)
                ):
                    continue
                store = (
                    stmt.expression
                    if isinstance(stmt, A.ExpressionStatementNode)
                    else stmt
                )
                if not (
                    isinstance(store, A.AssignmentNode)
                    and store.operator == "="
                    and isinstance(store.target, A.IdentifierNode)
                    and store.target.name == local.name
                    and _is_address(store.value)
                ):
                    continue
                base = store.value.operand
                while isinstance(base, A.MemberAccessNode):
                    base = base.object_expr
                if isinstance(base, A.IdentifierNode) and base.name != local.name:
                    self.given[local.name] = [
                        expr
                        for expr in self.given[local.name]
                        if expr is not local.initial_value
                    ]
                    local.initial_value = None

    def _add_array(self, node):
        """Add ``node``, a local array of pointers."""
        self.pointers[node.name] = pointer_array(node)
        self.arrays.add(node.name)
        elements = array_elements(node.initial_value)
        given = self.given.setdefault(node.name, [])
        given.extend(elements)
        if node.initial_value is not None and not elements:
            given.append(A.IdentifierNode(_OTHER))
        if elements and len(elements) != literal_int(node.var_type.size):
            given.append(A.IdentifierNode(_NULL))

    def give(self, target, value):
        """Note that the pointer ``target`` is given ``value``."""
        name = self.pointer_name(target)
        if name in self.pointers:
            self.given[name].append(value)
            self.assigned.add(name)
        elif self.parameters.get(name) is not None:
            self.given.setdefault(name, []).append(value)
            self.moved.add(name)

    def pointer_name(self, node):
        """The name of the variable that the pointer ``node`` is, or is an element of; ``None`` for other nodes."""
        if isinstance(node, A.ArrayAccessNode):
            name = getattr(node.array_expr, "name", None)
            return name if name in self.arrays else None
        return node.name if isinstance(node, A.IdentifierNode) else None

    def is_pointer_name(self, node):
        return isinstance(node, A.IdentifierNode) and (
            node.name in self.pointers or self.parameters.get(node.name) is not None
        )

    def tests_pointer(self):
        """Could the writer simplify a pointer test without gathering any arrays?"""
        for node in self.nodes:
            if isinstance(node, (A.FunctionNode, A.LambdaNode)):
                return True  # The walk stops at a nested function.
            if isinstance(node, _CONDITIONS):
                if self.is_pointer_name(node.condition):
                    return True
            elif isinstance(node, A.UnaryOpNode) and node.operator == "!":
                if self.is_pointer_name(node.operand):
                    return True
            elif isinstance(node, A.BinaryOpNode) and node.operator in (
                "&&",
                "||",
                "==",
                "!=",
            ):
                if self.is_pointer_name(node.left) or self.is_pointer_name(node.right):
                    return True
        return False

    def pointer_arguments(self, node):
        """``(parameter, argument)`` of each pointer that the call ``node`` passes to this function."""
        passed = zip(self.parameters.items(), node.arguments or [])
        return [
            (name, value) for (name, pointee), value in passed if pointee is not None
        ]

    def origins(self, node):
        """What the pointer ``node`` points into: names of variables and pointers, ``_NULL`` and ``_OTHER``."""
        if is_null_pointer(node) or getattr(node, "name", None) == _NULL:
            return {_NULL}
        if isinstance(node, A.ArrayAccessNode):
            return {self.pointer_name(node) or _OTHER}
        if isinstance(node, A.IdentifierNode):
            known = (
                node.name in self.pointers
                or self.parameters.get(node.name) is not None
                or self._is_array(node.name)
            )
            return {node.name} if known else {_OTHER}
        if isinstance(node, A.TernaryOpNode):
            return self.origins(node.true_expr) | self.origins(node.false_expr)
        if _is_step(node):
            return self.origins(node.operand)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            left = self.origins(node.left)
            if left == {_OTHER} and node.operator == "+":
                return self.origins(node.right)
            return left
        if _is_address(node):
            place = node.operand
            if isinstance(place, A.ArrayAccessNode):
                return self.origins(place.array_expr)
            if isinstance(place, A.UnaryOpNode) and place.operator == "*":
                return self.origins(place.operand)
            if isinstance(place, A.IdentifierNode) and place.name in self.variables:
                if not self._is_array(place.name):
                    return {place.name}
        return {_OTHER}

    def _is_array(self, name):
        declared = self.variables.get(name)
        return declared is not None and isinstance(declared.var_type, A.ArrayType)

    def reached(self, node):
        """:meth:`origins`, with what the local pointers among them are given in their place."""
        found, met, open_ = set(), set(), [node]
        while open_:
            for origin in self.origins(open_.pop()) - met:
                met.add(origin)
                open_.extend(self.given.get(origin, ()))
                if origin not in self.pointers:
                    found.add(origin)
        return found


class _Group:
    """The local variables ``members`` as one array: the first element of each is at its offset."""

    def __init__(self, name, element, lengths):
        self.name, self.element = name, element
        self.offsets, self.length = {}, 0
        for member, length in lengths.items():
            self.offsets[member] = self.length
            self.length += length

    def declaration(self):
        return A.VariableNode(
            self.name, A.ArrayType(self.element, _integer(self.length))
        )

    def at(self, index):
        return A.ArrayAccessNode(A.IdentifierNode(self.name), index)


class _Slot(NamedTuple):
    """What a call passes for a pointer parameter: the array number ``array`` of the call, or null if that is ``None``.

    ``nullable`` tells whether the index may be that of a null pointer, and ``outward`` whether the function brings the
    pointer back changed.
    """

    array: int | None
    nullable: bool = True
    outward: bool = False


class _Signature(NamedTuple):
    """The form of a function that a call needs: a :class:`_Slot` or ``None`` for each parameter, and the arrays."""

    slots: tuple = ()
    arrays: tuple = ()  # The key of the element type and the length of each.


class _Program:
    def __init__(self, program, target):
        self.program = program
        # SPIR-V output has no form for a pointer to a local variable that gets another value.
        self.takes_moved = str(target).lower() not in ("vulkan", "spirv")
        self.by_name = {}
        for function in program_function_nodes(program):
            self.by_name.setdefault(function.name, []).append(function)
        self.functions = {}  # By the id of the function's node.
        self.classes = {}  # The same way: the groups of names that need one array.
        self.instances = (
            {}
        )  # (id of the function's node, signature) -> the name of the function written for it.
        self.added = {}  # The same way -> the function.

    def lower(self):
        nodes = [node for functions in self.by_name.values() for node in functions]
        for node in nodes:
            if isinstance(getattr(node, "body", None), A.BlockNode):
                self.functions[id(node)] = _Function(node, workgroup=False)
        functions = self.functions.values()
        if not any(f.pointers or any(f.parameters.values()) for f in functions):
            return
        self.types = TypeTable(self.program)
        self._follow_references()
        self._settle_parameters()
        try:
            if not self._needed():
                return
            self.names = FreshNames(self.program)
            for key, function in list(self.functions.items()):
                if self.classes[key] and self._separate_names(function):
                    self.functions[key] = _Function(function.function, workgroup=False)
            self.classes = {}
            self._needed()
            self._write()
        except _Unwritable:
            return

    def _needed(self):
        """Whether a function has pointers that need an array, or is given null for one of its private pointers."""
        needed = [
            bool(self.classes_of(function)) for function in self.functions.values()
        ]
        return any(needed) or (self.gets_null and self._writes_nulls())

    def _writes_nulls(self):
        """A local pointer can start at null and receive a tile address before the call.

        With no groups to index, only a direct null argument can start a
        new specialization. Keep the writer for pointer tests as well.
        """
        for function in self.functions.values():
            if function.tests_pointer():
                return True
            for call in function.calls:
                callee = self.called(call)
                if callee is None:
                    continue
                if len(call.arguments or []) != len(callee.parameters):
                    return True
                if any(
                    is_null_pointer(arg) for _, arg in callee.pointer_arguments(call)
                ):
                    return True
        return False

    # The parameters -------------------------------------------------------------------------------------------
    def called(self, node):
        """The :class:`_Function` that ``node`` calls, or ``None``."""
        named = self.by_name.get(call_name(node), ())
        return self.functions.get(id(named[0])) if len(named) == 1 else None

    def _follow_references(self):
        """Give each pointer that is passed by reference what the function may point it at."""
        met, size = set(), -1
        while size != len(met):
            size = len(met)
            for caller in self.functions.values():
                for node in caller.calls:
                    callee = self.called(node)
                    if callee is None or not callee.outward:
                        continue
                    passed = dict(callee.pointer_arguments(node))
                    for name in callee.outward & passed.keys():
                        for origin in callee.reached(A.IdentifierNode(name)) - {name}:
                            if (id(node), name, origin) in met:
                                continue
                            met.add((id(node), name, origin))
                            if origin != _NULL and origin not in passed:
                                origin = _OTHER
                            value = passed.get(origin) or A.IdentifierNode(origin)
                            caller.give(passed[name], value)

    def _settle_parameters(self):
        """Find the parameters that take pointers to local variables only."""
        given = (
            {}
        )  # (id of the function's node, name) -> what its calls pass, as (caller, origins)
        self.gets_null = False
        for caller in self.functions.values():
            for node in caller.calls:
                callee = self.called(node)
                if callee is None:
                    continue
                for name, argument in callee.pointer_arguments(node):
                    origins = caller.reached(argument)
                    given.setdefault((id(callee.function), name), []).append(
                        (caller, origins)
                    )
        self.private = private = {
            (key, name) for key, name in given if name not in self.functions[key].shared
        }
        changed = True
        while changed:
            changed = False
            for place, passed in given.items():
                if place in private and any(
                    _OTHER in origins
                    or any(
                        (id(caller.function), name) not in private
                        for name in origins & caller.parameters.keys()
                    )
                    for caller, origins in passed
                ):
                    private.discard(place)
                    changed = True
        self.gets_null = any(
            _NULL in origins for place in private for _caller, origins in given[place]
        )

    def is_private(self, function, name):
        return (id(function.function), name) in self.private

    # The variables of one array -------------------------------------------------------------------------------
    def classes_of(self, function):
        """The groups of variables or parameters of ``function`` that one of its pointers may point into."""
        key = id(function.function)
        if key in self.classes:
            return self.classes[key]
        self.classes[key] = (
            []
        )  # A function that calls itself needs no more than its other calls.
        found = []
        for name in (*function.pointers, *(function.moved | function.outward)):
            reached = function.reached(A.IdentifierNode(name))
            chooses = (
                len(reached) > 1
                or name in function.arrays
                or name in function.outward
                or (name in function.assigned and not self.takes_moved)
            )
            private = all(
                self.is_private(function, parameter)
                for parameter in reached & function.parameters.keys()
            )
            if chooses and private and _OTHER not in reached:
                found.append(reached - {_NULL})
        for node in function.calls:
            callee = self.called(node)
            for name, argument in callee.pointer_arguments(node) if callee else ():
                reached = function.reached(argument)
                if len(reached) > 1 and self.is_private(callee, name):
                    found.append(reached - {_NULL})
            for linked in self.classes_of(callee) if callee else ():
                if linked & callee.parameters.keys():
                    passed = set()
                    for name, argument in callee.pointer_arguments(node):
                        if name in linked:
                            passed |= function.reached(argument)
                    if _OTHER in passed:
                        raise _Unwritable
                    found.append(passed - {_NULL})
        classes = []
        for group in filter(None, found):
            apart = []
            for other in classes:
                if other & group:
                    group = group | other
                else:
                    apart.append(other)
            classes = [*apart, group]
        for group in classes:
            self._check(function, group)
        self.classes[key] = classes
        return classes

    def _check(self, function, group):
        """Raise if the names of ``group`` cannot be one array."""
        parameters = group & function.parameters.keys()
        kinds = {self.types.key(function.parameters[name]) for name in parameters}
        if parameters:
            private = all(self.is_private(function, name) for name in parameters)
            if parameters != group or not private:
                raise _Unwritable
        for name in group - parameters:
            element, length = self.element(function.variables[name])
            if length is None:
                raise _Unwritable
            kinds.add(self.types.key(element))
        for name, pointee in function.pointers.items():
            if function.reached(A.IdentifierNode(name)) & group:
                kinds.add(self.types.key(pointee))
        if len(kinds) != 1 or None in kinds:
            raise _Unwritable

    def element(self, variable):
        """The element type and the length of the array that holds ``variable``; no length if none can."""
        declared, length = variable.var_type, 1
        if isinstance(declared, A.ArrayType):
            declared, length = declared.element_type, literal_int(declared.size)
        qualifiers = {str(name).lower() for name in variable.qualifiers or []}
        if (
            qualifiers - _OWN_QUALIFIERS
            or variable.attributes
            or isinstance(declared, (A.ArrayType, A.ReferenceType, A.PointerType))
            or self._has_defaults(declared)
        ):
            length = None
        return declared, length

    def _has_defaults(self, declared):
        name = getattr(declared, "name", None)
        return any(
            struct.name == name
            and any(
                getattr(member, "default_value", None) is not None
                for member in getattr(struct, "members", None) or []
            )
            for struct in iter_structs(self.program)
        )

    def _separate_names(self, function):
        """Give each variable of ``function`` that shares its name with another one a name of its own."""
        parameters = [
            parameter.name for parameter in function.function.parameters or []
        ]
        declared = parameters + [
            node.name for node in function.nodes if isinstance(node, A.VariableNode)
        ]
        names = {name for name in declared if declared.count(name) > 1}
        if names:
            renamer = ScopedRenamer(self.names.taken, _repeats(names, parameters))
            renamer.statements(function.function.body.statements or [], {})
        return bool(names)

    # Writing --------------------------------------------------------------------------------------------------
    def _write(self):
        called = {
            id(callee.function)
            for function in self.functions.values()
            for callee in map(self.called, function.calls)
            if callee is not None and callee is not function
        }
        self.open = []
        for key, function in self.functions.items():
            if key not in called:
                self.instance(function, _Signature())
        written = {}
        while self.open:
            key, signature = self.open.pop()
            function = self.functions[key]
            body, parameters = _Writer(self, function, signature).write()
            written[key, signature] = body, parameters
        self._replace(written)

    def instance(self, function, signature):
        """The name of ``function`` in the form ``signature``."""
        key = id(function.function), signature
        if key not in self.instances:
            name = function.function.name
            self.instances[key] = self.names.fresh(name) if signature.slots else name
            self.open.append(key)
        return self.instances[key]

    def _replace(self, written):
        # Group the different forms of a function in the order they
        # appear in written. Calls can select several array shapes.
        forms = {}
        for key in written:
            forms.setdefault(key[0], []).append(key)
        plain = _Signature()
        for functions in self._function_lists():
            for node in list(functions):
                keys = forms.get(id(node))
                # A lone ordinary function keeps its place. It gets its
                # body below, along with stage entries outside these lists.
                if not keys or (len(keys) == 1 and keys[0][1] == plain):
                    continue
                new = []
                for key in keys:
                    body, parameters = written[key]
                    form = node
                    if key[1].slots:
                        form = copy.copy(node)
                        form.name = self.instances[key]
                    new.append((form, body, parameters))
                for form, body, parameters in new:
                    form.body, form.parameters = body, parameters
                place = next(i for i, item in enumerate(functions) if item is node)
                functions[place : place + 1] = [form for form, _b, _p in new]
        for node in program_function_nodes(self.program):
            parts = written.get((id(node), plain))
            if parts is not None:
                node.body, node.parameters = parts

    def _function_lists(self):
        yield self.program.functions
        for stage in program_stages(self.program):
            if getattr(stage, "local_functions", None):
                yield stage.local_functions


class _Writer:
    """Writes the body of ``function`` in the form ``signature``, with its pointers as indices."""

    def __init__(self, program, function, signature):
        self.program, self.function, self.names = program, function, program.names
        self.signature = signature
        self.indices, self.members, self.null = {}, {}, set()
        self.declared, self.removed, self.spliced = [], [], []
        self.kept = set()  # The variables that keep their declarations.
        self.slots = {}
        self.parameters = list(function.function.parameters or [])
        if signature.slots:
            self._take_arrays()
        for names in program.classes_of(function):
            if not names & function.parameters.keys():
                self._declare_group(names)
        for name in function.pointers:
            for origin in function.reached(A.IdentifierNode(name)):
                group = self.members.get(origin) or self.slots.get(origin)
                if group is not None:
                    self.indices[name] = self.names.fresh(f"{name}_at"), group

    def _take_arrays(self):
        """Declare the parameters that the signature has in place of pointers."""
        signature, parameters, arrays = self.signature, [], {}
        for parameter, slot in zip(self.parameters, signature.slots):
            if slot is None:
                parameters.append(parameter)
                continue
            pointee = self.function.parameters[parameter.name]
            index = self.names.fresh(f"{parameter.name}_at")
            if slot.array is not None:
                if slot.array not in arrays:
                    _key, length = signature.arrays[slot.array]
                    name = self.names.fresh(f"{parameter.name}_in")
                    arrays[slot.array] = _Group(name, pointee, {None: length})
                    parameters.append(
                        A.ParameterNode(
                            name,
                            A.ArrayType(pointee, _integer(length)),
                            qualifiers=["inout"],
                        )
                    )
                parameters.append(
                    A.ParameterNode(
                        index,
                        A.PrimitiveType("int"),
                        qualifiers=["inout"] if slot.outward else [],
                    )
                )
                self.slots[parameter.name] = arrays[slot.array]
            else:
                self.declared.append(
                    A.VariableNode(index, A.PrimitiveType("int"), _integer(-1))
                )
            self.indices[parameter.name] = index, self.slots.get(parameter.name)
        linked = self.program.classes_of(self.function)
        for name, (index, group) in list(self.indices.items()):
            if group is None:
                names = next((names for names in linked if name in names), ())
                group = next(filter(None, map(self.slots.get, names)), None)
                if group is None:
                    pointee = self.function.parameters[name]
                    group = _Group(self.names.fresh(f"{name}_none"), pointee, {None: 1})
                    self.declared.append(group.declaration())
                self.indices[name] = index, group
                self.slots[name] = group
                if name not in self.function.moved:
                    self.null.add(name)
        self.parameters = parameters

    def _declare_group(self, names):
        variables = self.function.variables
        ordered = [name for name in variables if name in names]
        if self._stays(ordered):
            element, length = self.program.element(variables[ordered[0]])
            group = _Group(ordered[0], element, {ordered[0]: length})
            self.members[ordered[0]] = group
            self.kept.add(ordered[0])
            return
        stem = "_".join(ordered[:3]) if len(ordered) > 1 else f"{ordered[0]}_all"
        lengths = {name: self.program.element(variables[name])[1] for name in ordered}
        element = self.program.element(variables[ordered[0]])[0]
        group = _Group(self.names.fresh(stem), element, lengths)
        self.declared.append(group.declaration())
        self.members.update(dict.fromkeys(ordered, group))

    def _stays(self, names):
        """Whether the only variable of a group is an array whose scope holds all pointers into it."""
        if len(names) != 1 or not self.function._is_array(names[0]):
            return False
        for statement in self.function.function.body.statements:
            if statement is self.function.variables[names[0]]:
                return True
            for node in (statement, *statement.walk()):
                if isinstance(node, A.VariableNode) and node.name in (
                    self.function.pointers
                ):
                    if names[0] in self.function.reached(A.IdentifierNode(node.name)):
                        return False
        return False

    def write(self):
        body = clone(self.function.function.body)
        self._children(body)
        for statements, node in self.removed:
            statements[:] = [item for item in statements if item is not node]
        for statements, block in self.spliced:
            place = next(i for i, item in enumerate(statements) if item is block)
            statements[place : place + 1] = block.statements
        if self.declared:
            used = read_names(body)
            body.statements[0:0] = [node for node in self.declared if node.name in used]
        return body, self.parameters

    # Pointers -------------------------------------------------------------------------------------------------
    def group(self, node):
        """The group that the pointer ``node`` points into, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            if node.name in self.indices:
                array = node.name in self.function.arrays
                return None if array else self.indices[node.name][1]
            return self.members.get(node.name) if self._is_array(node) else None
        if isinstance(node, A.ArrayAccessNode):
            place = self.indices.get(self.function.pointer_name(node))
            return place[1] if place else None
        if isinstance(node, A.TernaryOpNode):
            return self.group(node.true_expr) or self.group(node.false_expr)
        if _is_step(node):
            return self.group(node.operand)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            left, right = self.group(node.left), self.group(node.right)
            return None if left and right else left or right
        if _is_address(node):
            place = node.operand
            if isinstance(place, A.ArrayAccessNode):
                return self.group(place.array_expr)
            if isinstance(place, A.UnaryOpNode) and place.operator == "*":
                return self.group(place.operand)
            if isinstance(place, A.IdentifierNode) and not self._is_array(place):
                return self.members.get(place.name)
        return None

    def _is_array(self, node):
        return self.function._is_array(node.name)

    def _place(self, node):
        """The variable, or the element of an array, that holds the index of the pointer ``node``, or ``None``."""
        name = self.function.pointer_name(node)
        if name not in self.indices:
            return None
        place = A.IdentifierNode(self.indices[name][0])
        if isinstance(node, A.ArrayAccessNode):
            return A.ArrayAccessNode(place, self._value(node.index_expr))
        return place

    def index(self, node):
        """The index in its group that the pointer ``node`` is."""
        if is_null_pointer(node):
            return _integer(-1)
        if self.group(node) and self.function.pointer_name(node) in self.indices:
            return self._place(node)
        if isinstance(node, A.IdentifierNode):
            if self.group(node):
                return _integer(self.group(node).offsets[node.name])
        elif isinstance(node, A.TernaryOpNode):
            condition = self._condition(node.condition)
            return A.TernaryOpNode(
                condition, self.index(node.true_expr), self.index(node.false_expr)
            )
        elif _is_step(node):
            if self.function.pointer_name(node.operand) in self.indices:
                return A.UnaryOpNode(
                    node.operator, self.index(node.operand), node.is_postfix
                )
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            if self.group(node.left):
                distance = _as_int(self._value(node.right))
                return _sum(self.index(node.left), distance, node.operator)
            if self.group(node.right) and node.operator == "+":
                return _sum(self.index(node.right), _as_int(self._value(node.left)))
        elif _is_address(node):
            place = node.operand
            if isinstance(place, A.ArrayAccessNode):
                step = _as_int(self._value(place.index_expr))
                return _sum(self.index(place.array_expr), step)
            if isinstance(place, A.UnaryOpNode):
                return self.index(place.operand)
            if self.group(node):
                return _integer(self.group(node).offsets[place.name])
        raise _Unwritable

    def _may_be_null(self, node):
        reached = self.function.reached(node)
        slots = dict(zip(self.function.parameters, self.signature.slots))
        return _NULL in reached or any(
            slots.get(name) and slots[name].nullable for name in reached
        )

    def is_set(self, node):
        """Whether the pointer ``node`` points at something, as an expression, or ``None`` if this cannot tell."""
        if is_null_pointer(node) or getattr(node, "name", None) in self.null:
            return _boolean(False)
        if self.group(node) is not None:
            if not self._may_be_null(node):
                return _boolean(True)
            return A.BinaryOpNode(self.index(node), ">=", _integer(0))
        reached = self.function.reached(node)
        known = self.function.variables.keys()
        if all(
            name in known or self.program.is_private(self.function, name)
            for name in reached
        ):
            return _boolean(True)
        return None

    # Expressions ----------------------------------------------------------------------------------------------
    def _children(self, node):
        """Write the children of ``node`` in place."""
        callee = isinstance(node, A.FunctionCallNode)
        for field, key in child_slot_list(node):
            if callee and field == "function":
                continue
            child = get_child(node, field, key)
            if field == "condition" and isinstance(node, _CONDITIONS):
                new = self._condition(child)
            elif isinstance(child, A.VariableNode):
                new = self._declaration(child, getattr(node, field), key)
            else:
                new = self._value(child)
            if new is not child:
                set_child(node, field, key, new)

    def _condition(self, node):
        """``node`` where a truth value is expected."""
        if self._points(node):
            test = self.is_set(node)
            if test is not None:
                return test
        return self._value(node)

    def _points(self, node):
        """Whether ``node`` is a pointer that this program may write."""
        if self.group(node) is not None:
            return True
        return self.function.is_pointer_name(node)

    def _value(self, node):
        """``node`` written as a value; its children are written in place."""
        written = self._pointer_use(node)
        if written is not None:
            return written
        if self.group(node) is not None:
            raise _Unwritable
        if isinstance(node, A.FunctionCallNode):
            self._call(node)
        else:
            self._children(node)
        return node

    def _pointer_use(self, node):
        """The form of ``node`` if it reads or changes a pointer or a variable of a group."""
        if isinstance(node, A.IdentifierNode):
            if node.name in self.function.arrays and node.name in self.indices:
                raise _Unwritable
            group = self.members.get(node.name)
            if group is not None and not self._is_array(node):
                return group.at(_integer(group.offsets[node.name]))
        elif isinstance(node, A.ArrayAccessNode):
            group = self.group(node.array_expr)
            if group is not None:
                step = _as_int(self._value(node.index_expr))
                return self._element(node.array_expr, step)
        elif isinstance(node, A.PointerAccessNode):
            if self.group(node.pointer_expr) is not None:
                return A.MemberAccessNode(self._element(node.pointer_expr), node.member)
        elif isinstance(node, A.UnaryOpNode):
            if node.operator == "*" and self.group(node.operand) is not None:
                return self._element(node.operand)
            if node.operator == "!":
                node.operand = self._condition(node.operand)
                return node
            if _is_step(node) and self.group(node):
                return self.index(node)
        elif isinstance(node, A.BinaryOpNode):
            return self._binary(node)
        elif isinstance(node, A.AssignmentNode):
            return self._assignment(node)
        return None

    def _element(self, pointer, step=None):
        """The element that is ``step`` elements after the one that ``pointer`` points at."""
        index = self.index(pointer)
        if self.function.reached(pointer) <= self.null:
            index = _integer(0)  # The program never gets here.
        elif step is not None:
            index = _sum(index, step)
        return self.group(pointer).at(index)

    def _binary(self, node):
        if node.operator in ("&&", "||"):
            set_child(node, "left", None, self._condition(node.left))
            set_child(node, "right", None, self._condition(node.right))
            return node
        if node.operator in ("==", "!="):
            for pointer, other in ((node.left, node.right), (node.right, node.left)):
                if is_null_pointer(other) and self._points(pointer):
                    test = self.is_set(pointer)
                    if test is None:
                        return None
                    return test if node.operator == "!=" else _negated(test)
        if node.operator in _COMPARISONS or node.operator == "-":
            left, right = self.group(node.left), self.group(node.right)
            if left is not None and right is not None:
                if left is not right:
                    raise _Unwritable
                return A.BinaryOpNode(
                    self.index(node.left), node.operator, self.index(node.right)
                )
        return None

    def _assignment(self, node):
        if self.group(node.target):
            index = self._place(node.target)
            if index is None:
                raise _Unwritable
            if node.operator == "=":
                return A.AssignmentNode(index, self.index(node.value), "=")
            return A.AssignmentNode(
                index, _as_int(self._value(node.value)), node.operator
            )
        return None

    def _call(self, node):
        callee = self.program.called(node)
        if callee is None:
            self._children(node)
            return
        pointers = dict(callee.pointer_arguments(node))
        slots, arrays, arguments = [], [], []
        for parameter, argument in zip(callee.parameters, node.arguments or []):
            pointer = pointers.get(parameter)
            if pointer is None or not self.program.is_private(callee, parameter):
                slots.append(None)
                arguments.append(self._value(argument))
                continue
            group = self.group(argument)
            if (
                is_null_pointer(argument)
                or getattr(argument, "name", None) in self.null
            ):
                if parameter in callee.outward:
                    raise _Unwritable
                slots.append(_Slot(None))
            elif group is None:
                slots.append(None)
                arguments.append(self._value(argument))
            else:
                if group not in arrays:
                    arrays.append(group)
                    arguments.append(A.IdentifierNode(group.name))
                outward = parameter in callee.outward
                index = self._place(argument) if outward else self.index(argument)
                if index is None:
                    raise _Unwritable
                slots.append(
                    _Slot(arrays.index(group), self._may_be_null(argument), outward)
                )
                arguments.append(index)
        self._keep_apart(callee, node, slots, arrays)
        signature = _Signature()
        if any(slots):
            shapes = [(self.program.types.key(g.element), g.length) for g in arrays]
            signature = _Signature(tuple(slots), tuple(shapes))
        name = self.program.instance(callee, signature)
        node.arguments[:] = arguments
        if node.args is not node.arguments:
            node.args = node.arguments
        if name != callee.function.name:
            node.function = node.name = A.IdentifierNode(name)

    def _keep_apart(self, callee, node, slots, arrays):
        """Raise if ``node`` passes an array and, by reference, one of its elements: a target copies both back."""
        names = {group.name for group in arrays}
        for parameter, slot, argument in zip(
            callee.function.parameters, slots, node.arguments or []
        ):
            by_reference = isinstance(parameter.param_type, A.ReferenceType) or (
                {"inout", "out"} & set(parameter.qualifiers or [])
            )
            if slot is None and by_reference:
                value = self._value(clone(argument))
                if any(
                    getattr(item, "name", None) in names
                    for item in (value, *value.walk())
                ):
                    raise _Unwritable

    # Declarations ---------------------------------------------------------------------------------------------
    def _declaration(self, node, holder, key):
        value = node.initial_value
        if node.name in self.function.arrays and node.name in self.indices:
            return self._array_of_indices(node)
        if node.name in self.indices:
            index = None if value is None else self.index(value)
            name = self.indices[node.name][0]
            return A.VariableNode(name, A.PrimitiveType("int"), index)
        if node.name not in self.members or node.name in self.kept:
            self._children(node)
            return node
        if not isinstance(holder, list):
            raise _Unwritable
        if value is None:
            self.removed.append((holder, node))
            return node
        written = self._initialization(node, self._value(value))
        if isinstance(written, A.BlockNode) and len(written.statements) > 1:
            if not isinstance(written.statements[0], A.VariableNode):
                self.spliced.append((holder, written))
        return written

    def _array_of_indices(self, node):
        elements = [self.index(item) for item in array_elements(node.initial_value)]
        length = literal_int(node.var_type.size)
        if length is None:
            raise _Unwritable
        elements += [_integer(-1)] * (length - len(elements)) if elements else []
        return A.VariableNode(
            self.indices[node.name][0],
            A.ArrayType(A.PrimitiveType("int"), _integer(length)),
            A.ArrayLiteralNode(elements) if elements else None,
        )

    def _initialization(self, node, value):
        """The statement that gives the variable ``node`` its initial ``value`` in its group."""
        group = self.members[node.name]
        offset = group.offsets[node.name]
        element, length = self.program.element(node)
        is_array = isinstance(node.var_type, A.ArrayType)
        listed = value.elements if isinstance(value, A.ArrayLiteralNode) else None

        def store(index, item):
            return A.ExpressionStatementNode(
                A.AssignmentNode(group.at(index), item, "=")
            )

        if not is_array and listed is None:
            return store(_integer(offset), value)
        if is_array and listed is None:
            raise _Unwritable
        name = self.names.fresh(f"{node.name}_first")
        declared = A.VariableNode(name, node.var_type, value)
        first = A.IdentifierNode(name)
        if not is_array:
            return A.BlockNode([declared, store(_integer(offset), first)])
        if length <= _COPIED_ONE_BY_ONE:
            if len(listed) == length and not any(
                isinstance(item, A.ArrayLiteralNode) for item in listed
            ):
                return A.BlockNode(
                    [
                        store(_integer(offset + place), item)
                        for place, item in enumerate(listed)
                    ]
                )
            return A.BlockNode(
                [
                    declared,
                    *(
                        store(
                            _integer(offset + place),
                            A.ArrayAccessNode(clone(first), _integer(place)),
                        )
                        for place in range(length)
                    ),
                ]
            )
        counter = self.names.fresh("place")
        place = A.IdentifierNode(counter)
        copy = A.ForNode(
            A.VariableNode(counter, A.PrimitiveType("int"), _integer(0)),
            A.BinaryOpNode(clone(place), "<", _integer(length)),
            A.UnaryOpNode("++", clone(place)),
            A.BlockNode(
                [
                    store(
                        _sum(clone(place), _integer(offset)),
                        A.ArrayAccessNode(first, clone(place)),
                    )
                ]
            ),
        )
        return A.BlockNode([declared, copy])


def _negated(test):
    if isinstance(test, A.LiteralNode):
        return _boolean(not test.value)
    if isinstance(test, A.BinaryOpNode):
        return A.BinaryOpNode(test.left, "<", test.right)
    return A.UnaryOpNode("!", test)
