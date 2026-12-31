"""Functions that give pointers back through their parameters, for targets whose pointers name fixed memory.

::

    void halves(const int* v, const int** low, const int** high, int n) { *low = v; *high = v + n; }
    void turn(int*& from, int*& to) { int* kept = from; from = to; to = kept; }

A target without pointers writes one as a buffer and an index, and Metal, WGSL and SPIR-V ask for the memory that each
one points into. Neither can be told of a pointer that a call assigns. :func:`write_pointer_outputs` takes two steps:

* A parameter ``T** p`` that the function only reads and writes as ``*p``, and that every call gives ``&place``, becomes
  the reference ``T*& p``: ``*p`` is ``p`` and ``&place`` is ``place``. References whose function only moves them
  (``++p``, ``p += n``) are written by :mod:`.local_references`. A variable ``T** p = &place`` that keeps its value is
  ``&place`` too.
* The calls of a function that assigns a reference another pointer are written out where they stand
  (:class:`.warp_helpers.HelperInliner`), with the reference's argument in its place.

  So are those of a function that gets an array of pointers (``T** list``), whose elements are then the array's, and
  of one whose result is a pointer that no expression of its arguments gives, such as a search that returns
  ``&nodes[i]`` or ``nullptr``. The target then writes the caller's variable that holds the result.

A call in a condition that is evaluated repeatedly or not always gets a statement first (:mod:`.calls_ahead`). A
function that keeps variables in group memory, or is overloaded or recursive, keeps its calls, and so does the whole
program when one of its calls cannot be written out, such as one beside an operand that the function changes.
"""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

from .. import ast as A
from .builtin_input_reads import stage_entries
from .calls_ahead import move_calls_ahead
from .hub_types import call_name, is_pure_callee, iter_functions
from .memory_places import root_name
from .pointer_members import _drop_functions, _nodes, _taken
from .returned_pointers import TARGETS as POINTERLESS
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .warp_helpers import HelperInliner

__all__ = ["write_pointer_outputs"]

# CrossGL text, and the languages whose functions take such pointers as they are.
_KEEP_POINTERS = frozenset({"", "cgl", "crossgl", "cuda", "hip"})
_REFERENCES = frozenset({"inout", "out"})
_STEPS = frozenset({"+", "-"})


class _Kept(Exception):
    """A call that cannot be written out."""


def _pointee(kind):
    """The type a pointer type points to, or ``None`` for another type."""
    if isinstance(kind, A.PointerType):
        return kind.pointee_type
    if isinstance(kind, A.NamedType) and kind.name == "ptr" and kind.generic_args:
        return kind.generic_args[0]
    return None


def _qualifiers(parameter):
    return {str(name).lower() for name in parameter.qualifiers or []}


def _pointer_of(kind):
    """The pointer that ``kind`` points to. ``device int** p`` names the memory of the ``int`` on the outer pointer."""
    pointer = _pointee(kind)
    if not (isinstance(kind, A.PointerType) and isinstance(pointer, A.PointerType)):
        return pointer
    pointer = copy.copy(pointer)
    pointer.address_space = pointer.address_space or kind.address_space
    pointer.is_mutable = pointer.is_mutable and kind.is_mutable
    return pointer


def _points_to_pointer(parameter):
    return _pointee(_pointee(parameter.param_type)) is not None


def _is_pointer_reference(parameter):
    return _pointee(parameter.param_type) is not None and bool(
        _qualifiers(parameter) & _REFERENCES
    )


def _pointed(node):
    """The name ``p`` of ``*p`` or ``p[0]``, else ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "*":
        node = node.operand
    elif (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.index_expr, A.LiteralNode)
        and node.index_expr.value in (0, "0")
    ):
        node = node.array_expr
    else:
        return None
    return node.name if isinstance(node, A.IdentifierNode) else None


def _address(node):
    """The place whose address ``node`` takes, else ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "&":
        return node.operand
    return None


class _References:
    """Turns the parameters that point to a pointer into references to it."""

    def __init__(self, functions):
        self.functions = functions
        named = defaultdict(list)
        for function in functions:
            named[function.name].append(function)
        # Function name -> the places of its parameters that point to a pointer.
        self.places = {
            name: {
                index
                for index, parameter in enumerate(found[0].parameters or [])
                if _points_to_pointer(parameter)
                and not _qualifiers(parameter) & _REFERENCES
            }
            for name, found in named.items()
            if len(found) == 1 and not _keeps_group_memory(found[0])
        }
        self.places = {name: places for name, places in self.places.items() if places}

    def run(self):
        while self.places:
            wrong = {
                key
                for function in self.functions
                for key in self._misused(function, function.body)
            }
            if not wrong:
                break
            for name, index in wrong:
                self.places.get(name, set()).discard(index)
            self.places = {name: found for name, found in self.places.items() if found}
        if not self.places:
            return
        for function in self.functions:
            self._rewrite(function.body, self._names(function))
            for index in self.places.get(function.name, ()):
                parameter = function.parameters[index]
                parameter.param_type = _pointer_of(parameter.param_type)
                if hasattr(parameter, "vtype"):
                    parameter.vtype = parameter.param_type
                parameter.qualifiers = [*(parameter.qualifiers or []), "inout"]

    def _names(self, function):
        """The names of the parameters of ``function`` that become references, with their places."""
        places = self.places.get(function.name, ())
        return {function.parameters[index].name: index for index in places}

    def _misused(self, function, body):
        """The ``(function name, place)`` of the parameters that ``body`` uses as no reference can be."""
        names = self._names(function)
        pending = [body]
        while pending:
            node = pending.pop()
            if node is None:
                continue
            if _pointed(node) in names:
                continue
            if isinstance(node, A.IdentifierNode) and node.name in names:
                yield function.name, names[node.name]
                continue
            if isinstance(node, A.VariableNode) and node.name in names:
                yield function.name, names[node.name]
            given = ()
            if isinstance(node, A.FunctionCallNode):
                called = call_name(node)
                given = self.places.get(called, ())
                arguments = node.arguments or []
                for index in given:
                    argument = arguments[index] if index < len(arguments) else None
                    passed = isinstance(argument, A.IdentifierNode) and (
                        argument.name in names
                    )
                    place = _address(argument)
                    if not passed and (place is None or not is_pure(place)):
                        yield called, index
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                if isinstance(node, A.FunctionCallNode) and field == "function":
                    if len(given) == 0 and isinstance(child, A.IdentifierNode):
                        continue
                    continue
                if key in given and isinstance(child, A.IdentifierNode):
                    continue
                if isinstance(child, A.IdentifierNode) and child.name in self.places:
                    # The function is an argument or a value itself.
                    for index in self.places[child.name]:
                        yield child.name, index
                pending.append(child)

    def _rewrite(self, node, names):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if _pointed(child) in names:
                reference = A.IdentifierNode(_pointed(child))
                reference.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, reference)
            elif child is not None:
                self._rewrite(child, names)
        if isinstance(node, A.FunctionCallNode):
            for index in self.places.get(call_name(node), ()):
                place = _address(node.arguments[index])
                if place is not None:
                    node.arguments[index] = place


def _write_fixed_pointers(function):
    """Write ``&place`` for each variable ``T** p = &place`` of ``function`` that nothing changes."""
    nodes = list(_nodes(function.body))
    declared = Counter(n.name for n in nodes if isinstance(n, A.VariableNode))
    declared.update(p.name for p in function.parameters or [])
    fixed = {
        node.name: _address(node.initial_value)
        for block in nodes
        if isinstance(block, A.BlockNode)
        for node in block.statements or []
        if isinstance(node, A.VariableNode)
        and _pointee(_pointee(node.var_type)) is not None
        and isinstance(_address(node.initial_value), A.IdentifierNode)
        and declared[node.name] == declared[_address(node.initial_value).name] == 1
    }
    for node in nodes:
        changed = None
        if isinstance(node, A.AssignmentNode):
            changed = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            changed = node.operand
        if isinstance(changed, A.IdentifierNode):
            fixed.pop(changed.name, None)
    if fixed:
        _write_places(function.body, fixed)


def _write_places(node, fixed):
    if isinstance(node, A.BlockNode):
        node.statements = [
            statement
            for statement in node.statements or []
            if not (isinstance(statement, A.VariableNode) and statement.name in fixed)
        ]
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if _pointed(child) in fixed:
            set_child(node, field, key, clone(fixed[_pointed(child)]))
        elif isinstance(child, A.IdentifierNode) and child.name in fixed:
            set_child(node, field, key, A.UnaryOpNode("&", clone(fixed[child.name])))
        elif child is not None:
            _write_places(child, fixed)


def _assigns_another(function, names, chosen):
    """Whether ``function``, or one of ``chosen`` that it calls, gives its references ``names`` another pointer.

    A step from the pointer that the reference holds is no other pointer.
    """
    for node in _nodes(function.body):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in chosen:
            if any(
                isinstance(argument, A.IdentifierNode) and argument.name in names
                for argument in node.arguments or []
            ):
                return True
        if not (isinstance(node, A.AssignmentNode) and node.operator == "="):
            continue
        target, value = node.target, node.value
        if not (isinstance(target, A.IdentifierNode) and target.name in names):
            continue
        while isinstance(value, A.BinaryOpNode) and value.operator in _STEPS:
            value = value.left
        if not (isinstance(value, A.IdentifierNode) and value.name == target.name):
            return True
    return False


def _names_its_memory(function):
    """Whether each pointer that ``function`` gives back says what memory it points into, as Metal's own do."""
    return all(
        isinstance(p.param_type, A.PointerType)
        for p in function.parameters or []
        if _points_to_pointer(p) or _is_pointer_reference(p)
    )


def _keeps_group_memory(function):
    return any(
        isinstance(node, A.VariableNode)
        and {"workgroup", "groupshared", "threadgroup", "shared"}
        & {str(name).lower() for name in node.qualifiers or []}
        for node in _nodes(function.body)
    )


def _changes_memory(function, chosen):
    """Whether ``function`` may change anything but its variables and references."""
    own = {p.name for p in function.parameters or []}
    own |= {n.name for n in _nodes(function.body) if isinstance(n, A.VariableNode)}
    for node in _nodes(function.body):
        if isinstance(node, A.FunctionCallNode):
            if call_name(node) not in chosen and not is_pure_callee(call_name(node)):
                return True
        changed = None
        if isinstance(node, A.AssignmentNode):
            changed = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            changed = node.operand
        while isinstance(changed, A.MemberAccessNode):
            changed = changed.object_expr
        if changed is not None and not (
            isinstance(changed, A.IdentifierNode) and changed.name in own
        ):
            return True
    return False


def _addressed_references(written):
    """Parameters of inlined helpers that must keep the address of their argument.

    Follow an address back through calls such as ``forward(p, v)`` that
    pass a reference on to a second helper writing ``p = &v``.
    """
    addressed, forwarded = set(), defaultdict(set)
    for function in written.values():
        references = {
            p.name: id(p)
            for p in function.parameters or []
            if _pointee(p.param_type) is None
            and _qualifiers(p) & {"in", "inout", "out"}
        }
        if not references:
            continue
        for node in _nodes(function.body):
            place = _address(node)
            if place is not None:
                param = references.get(root_name(place))
                if param is not None:
                    addressed.add(param)
            elif isinstance(node, A.FunctionCallNode):
                called = written.get(call_name(node))
                if called is not None:
                    for formal, actual in zip(called.parameters, node.arguments or []):
                        param = references.get(root_name(actual))
                        if param is not None:
                            forwarded[id(formal)].add(param)
    pending = list(addressed)
    while pending:
        for caller in forwarded.get(pending.pop(), ()):
            if caller not in addressed:
                addressed.add(caller)
                pending.append(caller)
    return addressed


class _PointerOutputs(HelperInliner):
    """Writes out the calls of the functions that assign their references other pointers."""

    leaves_loops = True

    def __init__(self, program, chosen):
        super().__init__(program, lambda node: False, self._refuse, _taken(program))
        self.chosen = chosen
        self.functions = [f for f in iter_functions(program) if f.body is not None]
        written = {f.name: f for f in self.functions if f.name in chosen}
        self.addressed = _addressed_references(written)
        # The variables that the calls can change, and whether they can change memory too.
        self.changed = {
            item.name
            for function in self.functions
            for node in _nodes(function.body)
            if isinstance(node, A.FunctionCallNode) and call_name(node) in chosen
            for parameter, argument in zip(
                written[call_name(node)].parameters, node.arguments or []
            )
            if _points_to_pointer(parameter) or _qualifiers(parameter) & _REFERENCES
            for item in _nodes(argument)
            if isinstance(item, A.IdentifierNode)
        }
        self.changes_memory = any(
            _changes_memory(function, chosen) for function in written.values()
        )

    @staticmethod
    def _refuse(what, _reason, _node):
        raise _Kept(what)

    def names_storage(self, parameter):
        # A pointer parameter becomes a pointer variable, which keeps its value when the argument is assigned.
        return isinstance(parameter.param_type, A.ArrayType)

    def names_variable(self, parameter, argument):
        given = self.scope.node_type(argument)
        if isinstance(given, A.ArrayType):
            return _pointee(_pointee(parameter.param_type)) is not None
        if self.binds_reference(parameter):
            return True
        return _is_pointer_reference(parameter) and _pointee(given) is not None

    def binds_reference(self, parameter):
        return id(parameter) in self.addressed

    def is_repeatable(self, node):
        reads = [item for item in _nodes(node) if not isinstance(item, A.LiteralNode)]
        return is_pure(node) and not any(
            (
                item.name in self.changed
                if isinstance(item, A.IdentifierNode)
                else self.changes_memory
                and (_pointed(item) or isinstance(item, A.ArrayAccessNode))
            )
            for item in reads
        )

    def run(self):
        ids = {id(f) for f in self.functions if f.name in self.chosen}
        helpers = self.helpers(self.functions)
        for function in self.functions:
            if id(function) not in ids:
                self.entry(function, helpers, ids, self.chosen)
        _drop_functions(self.program, ids)


def write_pointer_outputs(program, target) -> None:
    """Write the pointers that functions give back through their parameters in the functions that call them."""
    target = str(target or "").lower()
    if target in _KEEP_POINTERS or not isinstance(program, A.ShaderNode):
        return
    every = [f for f in iter_functions(program) if f.body is not None]
    for function in every:
        _write_fixed_pointers(function)
    returning = _returned_pointers(program, every, target)
    functions = [
        function
        for function in every
        if any(
            _points_to_pointer(p) or _is_pointer_reference(p)
            for p in function.parameters or []
        )
    ]
    if not functions and not returning:
        return
    _References(every).run()
    names = [function.name for function in iter_functions(program)]
    candidates = {
        function.name: function
        for function in functions
        if names.count(function.name) == 1
        and not _keeps_group_memory(function)
        and not (target == "metal" and _names_its_memory(function))
    }
    chosen, found = set(), True
    while found:
        found = {
            name
            for name, function in candidates.items()
            if name not in chosen
            and (
                _assigns_another(
                    function,
                    {p.name for p in function.parameters if _is_pointer_reference(p)},
                    chosen,
                )
                or any(_points_to_pointer(p) for p in function.parameters)
            )
        }
        chosen |= found
    for names in (chosen | returning, chosen) if returning else (chosen,):
        if not names:
            return
        written = copy.deepcopy(program)
        move_calls_ahead(written, names)
        try:
            _PointerOutputs(written, names).run()
        except _Kept:
            continue
        vars(program).update(vars(written))
        return


def _returned_pointers(program, functions, target):
    """The names of the functions whose result is a pointer that no expression of their arguments gives."""
    if target not in POINTERLESS or not any(
        entry for _, entry, _, _ in stage_entries(program)
    ):
        # The functions of a library without entry points are for others to call.
        return set()
    called = Counter(function.name for function in iter_functions(program))
    return {
        function.name
        for function in functions
        if _pointee(function.return_type) is not None
        and called[function.name] == 1
        and not function.generic_params
        and not _keeps_group_memory(function)
    }
