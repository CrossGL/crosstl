"""Reference parameters that a call gives overlapping parts of one variable.

A Metal reference is another name for its argument (C++14 [dcl.ref]), so the function below reads what it wrote through
``x``, and a method reads what it wrote through a reference to a member of its own structure::

    void grow(thread S& s, thread float& x) { x += 2.0f; s.b += s.a; }      grow(s, s.a);

The targets pass each parameter by value-result (HLSL, GLSL and Slang), or a ``const`` reference as a copy, so ``s.a``
had its old value and the last copy stored won. WGSL refuses two pointers to one variable, and so do Rust and Mojo.
:func:`share_overlapping_references` calls a function of its own, which has the variable alone and names its parts::

    void grow_overlapping(thread S& s) { s.a += 2.0f; s.b += s.a; }         grow_overlapping(s);

An index that is not a literal becomes a parameter, so it is evaluated once, at its turn. Where no argument contains
the others, as in ``add(v[i], v[j])`` with indices that may be equal, the function takes the variable that contains
both. A function that only moves values, as ``swap`` does, keeps its parameters: its copies end with the same values.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .. import ast as A
from ..codegen.reference_aliases import indices_provably_differ, structural_key
from .declaration_scopes import FreshNames
from .hub_types import call_name, iter_functions, type_from_node
from .local_references import replace_references
from .memory_places import literal_int
from .overloaded_functions import fitting_overloads
from .reference_call_order import FunctionWrites
from .rewrite import call, clone, is_pure, iter_subtree_nodes
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["share_overlapping_references"]

# These have references or pointers of their own.
_REFERRING = frozenset({"", "cgl", "crossgl", "metal", "cuda", "hip", "opencl"})
# Their generators share the parameters that get one and the same variable (:mod:`..codegen.reference_aliases`).
_SHARING_EQUAL = frozenset({"directx", "opengl"})
# :mod:`.aliased_references` makes pointers of ``inout`` parameters that get two elements of one array, unless the
# function has overloads.
_POINTING_AT_ELEMENTS = frozenset({"wgsl", "webgpu"})
_MEMBER, _INDEX, _LANES = ".", "[", "~"
_APART, _TOGETHER, _UNKNOWN = "apart", "together", "unknown"
_MOVES = frozenset({"++", "--", "&"})
_PRIVATE = frozenset({"thread", "private"})
_LANE_SETS = ("xyzw", "rgba", "stpq")


class _Step(NamedTuple):
    """One step from a variable to a part of it."""

    kind: str
    value: Any


_FIRST = _Step(_INDEX, A.LiteralNode(0, A.PrimitiveType("int")))


class _Given(NamedTuple):
    """The argument of a reference or a pointer: the steps from ``variable`` to what it designates."""

    position: int
    variable: str
    path: tuple
    # How many steps lead to what the parameter can reach. A pointer to an element can move to the others.
    reach: int
    pointer: bool

    @property
    def reached(self):
        return self.path[: self.reach]


def _qualifiers(parameter):
    return {str(q).lower() for q in parameter.qualifiers or []}


def _is_reference(parameter):
    qualifiers = _qualifiers(parameter)
    return (
        "thread" in qualifiers
        and bool(qualifiers & {"in", "inout", "out"})
        and not isinstance(parameter.param_type, (A.PointerType, A.ReferenceType))
    )


def _is_pointer(parameter):
    declared = parameter.param_type
    return (
        isinstance(declared, A.PointerType)
        and str(declared.address_space or "").lower() in _PRIVATE
        and not _qualifiers(parameter) & {"inout", "out"}
    )


def _is_constant(parameter):
    return not _qualifiers(parameter) & {"inout", "out"}


def _path(expression, pointers):
    """The variable that ``expression`` designates a part of and the steps to it, or ``(None, ())``.

    ``pointers`` holds what the pointer variables that never move were given.
    """
    steps = []
    while not isinstance(expression, A.IdentifierNode):
        if isinstance(expression, A.MemberAccessNode):
            steps.append(_Step(_MEMBER, expression.member))
            expression = expression.object_expr
        elif isinstance(expression, A.ArrayAccessNode):
            steps.append(_Step(_INDEX, expression.index_expr))
            expression = expression.array_expr
        elif isinstance(expression, A.SwizzleNode):
            steps.append(_Step(_LANES, expression.components))
            expression = expression.vector_expr
        elif isinstance(expression, A.PointerAccessNode):
            steps += [_Step(_MEMBER, expression.member), _FIRST]
            expression = expression.pointer_expr
        elif isinstance(expression, A.UnaryOpNode) and expression.operator == "*":
            steps.append(_FIRST)
            expression = expression.operand
        else:
            return None, ()
    steps.reverse()
    held = pointers.get(expression.name)
    if held is None:
        return expression.name, tuple(steps)
    variable, path, _reach = held
    if not steps or steps[0].kind != _INDEX:
        return None, ()
    if path and path[-1].kind == _INDEX:
        return variable, (*path[:-1], _moved(path[-1], steps[0].value), *steps[1:])
    if literal_int(steps[0].value) != 0:
        return None, ()
    return variable, (*path, *steps[1:])


def _moved(step, offset):
    """The step to the element ``offset`` after the one that ``step`` leads to."""
    if literal_int(offset) == 0:
        return step
    if literal_int(step.value) == 0:
        return _Step(_INDEX, offset)
    return _Step(_INDEX, A.BinaryOpNode(step.value, "+", offset))


def _pointee(expression, pointers, scope):
    """``(variable, steps, reach)`` of what the pointer ``expression`` points at, or ``None``."""
    if isinstance(expression, A.UnaryOpNode) and expression.operator == "&":
        variable, path = _path(expression.operand, pointers)
        if variable is None:
            return None
        return variable, path, len(path) - bool(path and path[-1].kind == _INDEX)
    if isinstance(expression, A.BinaryOpNode) and expression.operator == "+":
        found = _pointee(expression.left, pointers, scope)
        if found is None or found[2] == len(found[1]):
            return None
        variable, path, reach = found
        return variable, (*path[:-1], _moved(path[-1], expression.right)), reach
    if isinstance(expression, A.IdentifierNode) and expression.name in pointers:
        return pointers[expression.name]
    if isinstance(scope.node_type(expression), (A.ArrayType, A.PointerType)):
        variable, path = _path(expression, pointers)
        return None if variable is None else (variable, (*path, _FIRST), len(path))
    return None


def _place(variable, path):
    """The expression for the part of ``variable`` that ``path`` leads to."""
    place = A.IdentifierNode(variable)
    for step in path:
        if step.kind == _MEMBER:
            place = A.MemberAccessNode(place, step.value)
        elif step.kind == _LANES:
            place = A.SwizzleNode(place, step.value)
        else:
            place = A.ArrayAccessNode(place, clone(step.value))
    return place


def _compare(first, second):
    """Whether two steps from one place lead to parts that never overlap, to one part, or neither is known."""
    if first.kind != second.kind:
        return _UNKNOWN
    if first.kind == _INDEX:
        if not is_pure(first.value) or not is_pure(second.value):
            return _UNKNOWN
        if structural_key(first.value) == structural_key(second.value):
            return _TOGETHER
        if indices_provably_differ(first.value, second.value, literal_int):
            return _APART
        return _UNKNOWN
    if first.value == second.value:
        return _TOGETHER
    for letters in _LANE_SETS:
        if first.kind == _LANES and not set(first.value + second.value) - set(letters):
            return _UNKNOWN if set(first.value) & set(second.value) else _APART
    return _UNKNOWN if first.kind == _LANES else _APART


def _may_meet(first, second):
    """Whether two paths from one variable may lead to parts that overlap."""
    for steps in zip(first, second):
        found = _compare(*steps)
        if found != _TOGETHER:
            return found == _UNKNOWN
    return True


def _shared_depth(paths):
    """How many steps all ``paths`` share."""
    for depth, steps in enumerate(zip(*paths)):
        if any(_compare(steps[0], step) != _TOGETHER for step in steps[1:]):
            return depth
    return min(map(len, paths))


class _Overlap(NamedTuple):
    """The arguments ``given`` of a call that designate parts of what ``depth`` steps from their variable lead to."""

    given: tuple
    depth: int
    container: int | None  # The position whose argument is that whole.
    whole: Any  # Its type, unless it has a parameter.

    @property
    def first(self):
        return self.given[0].position

    @property
    def place(self):
        return _place(self.given[0].variable, self.given[0].path[: self.depth])


class _Calls(ScopedWalker):
    """Finds the calls that give references overlapping parts of a variable."""

    infers_locals = True

    def __init__(self, program, target, functions):
        super().__init__(program)
        self.target = target
        self.functions = functions
        self.writes = FunctionWrites(program)
        self.found = []
        self.pointers = {}
        self.moving = set()

    def run(self, function, stage):
        self.pointers = {}
        self.moving = self._moving_pointers(function)
        super().run(function, stage)

    def _moving_pointers(self, function):
        """The names of pointer variables that may point at something else later."""
        moving = set()
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.AssignmentNode):
                moving.add(getattr(node.target, "name", None))
            elif isinstance(node, A.UnaryOpNode) and node.operator in _MOVES:
                moving.add(getattr(node.operand, "name", None))
        return moving

    def visit_declaration(self, node):
        # A block before this one may have had a pointer of this name. :mod:`.pointed_locals` renames those in scope.
        self.pointers.pop(node.name, None)
        if not isinstance(node.var_type, A.PointerType) or node.name in self.moving:
            return
        found = _pointee(node.initial_value, self.pointers, self.scope)
        if found is not None and all(
            step.kind != _INDEX or literal_int(step.value) is not None
            for step in found[1]
        ):
            self.pointers[node.name] = found

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        candidates = self.functions.get(call_name(node))
        arity = len(node.arguments or [])
        candidates = [f for f in candidates or [] if len(f.parameters or []) == arity]
        if not any(map(_has_references, candidates)):
            return
        if len(candidates) > 1:
            candidates = fitting_overloads(candidates, node, self.scope)
        if len(candidates) != 1 or candidates[0].generic_params:
            return
        overlaps = list(self._overlaps(node, candidates[0]))
        if overlaps:
            types = {
                step.value: self.scope.infer(step.value)
                for overlap in overlaps
                for given in overlap.given
                for step in given.path
                if step.kind == _INDEX
            }
            self.found.append((node, candidates[0], overlaps, types))

    def _overlaps(self, node, function):
        by_variable = {}
        for position, parameter in enumerate(function.parameters):
            argument = node.arguments[position]
            if _is_reference(parameter):
                variable, path = _path(argument, self.pointers)
                if variable is None or self._is_copy(parameter, variable, path):
                    continue
                given = _Given(position, variable, path, len(path), False)
            elif _is_pointer(parameter):
                found = _pointee(argument, self.pointers, self.scope)
                if found is None:
                    continue
                given = _Given(position, *found, True)
            else:
                continue
            by_variable.setdefault(given.variable, []).append(given)
        key = self.writes.key(node)
        for found in by_variable.values():
            if len(found) > 1:
                for group in self._groups(key, found):
                    overlap = self._overlap(function, group)
                    if overlap is not None:
                        yield overlap

    def _is_copy(self, parameter, variable, path):
        """Whether a ``const`` reference is bound to a temporary object with the value of its argument."""
        if not _is_constant(parameter) or not path:
            return False
        if path[-1].kind == _LANES:
            return True
        held = self.scope.infer(_place(variable, path[:-1]))
        if held is not None and held.lanes > 1:
            return True
        given = self.scope.infer(_place(variable, path))
        taken = type_from_node(parameter.param_type)
        return given is not None and taken is not None and given != taken

    def _groups(self, key, found):
        """The sets of arguments whose parts of one variable overlap and are written."""
        groups = []
        for given in found:
            joined, apart = [given], []
            for group in groups:
                if any(self._meet(key, given, other) for other in group):
                    joined = group + joined
                else:
                    apart.append(group)
            groups = [*apart, joined]
        # The generators share the memory of pointers among each other.
        return [
            tuple(sorted(group, key=lambda given: given.position))
            for group in groups
            if len(group) > 1 and not all(given.pointer for given in group)
        ]

    def _meet(self, key, first, second):
        """Whether two arguments may overlap and the function writes one of them."""
        written = self.writes.written
        if not {(key, first.position), (key, second.position)} & written:
            return False
        return _may_meet(first.reached, second.reached)

    def _overlap(self, function, group):
        depth = _shared_depth([given.reached for given in group])
        alone = len(self.functions[function.name]) == 1
        whole = [g.position for g in group if len(g.path) == depth and not g.pointer]
        if whole:
            if len(whole) == len(group) and alone and self.target in _SHARING_EQUAL:
                return None
            written = [p for p in whole if not _is_constant(function.parameters[p])]
            return _Overlap(group, depth, (written or whole)[0], None)
        if not any(given.pointer for given in group):
            if self.target in _POINTING_AT_ELEMENTS:
                if alone and not any(
                    _is_constant(function.parameters[given.position]) for given in group
                ):
                    return None
            elif _only_moves(function):
                return None
        overlap = _Overlap(group, depth, None, None)
        declared = self.scope.node_type(overlap.place)
        return None if declared is None else overlap._replace(whole=declared)


def _has_references(function):
    """Whether two parameters of ``function`` may refer to one variable, and one of them is a reference."""
    parameters = function.parameters or []
    references = sum(map(_is_reference, parameters))
    return references > 0 and references + sum(map(_is_pointer, parameters)) > 1


def _may_share(node, function):
    """Whether ``node``, a call of ``function``, may give a reference and another parameter one variable."""
    if len(node.arguments or []) != len(function.parameters or []):
        return False
    names, points = [], False
    for parameter, argument in zip(function.parameters, node.arguments):
        if _is_reference(parameter):
            names.append(_path(argument, {})[0])
        elif _is_pointer(parameter):
            if isinstance(argument, A.UnaryOpNode) and argument.operator == "&":
                names.append(_path(argument.operand, {})[0])
            else:
                points = True
    names = [name for name in names if name is not None]
    return bool(names) and (points or len(set(names)) < len(names))


def _only_moves(function):
    """Whether the function only copies variables, as ``swap`` does."""
    return all(
        (
            isinstance(node, A.VariableNode)
            and isinstance(node.initial_value, A.IdentifierNode)
        )
        or (
            isinstance(
                assignment := getattr(node, "expression", node), A.AssignmentNode
            )
            and assignment.operator == "="
            and isinstance(assignment.target, A.IdentifierNode)
            and isinstance(assignment.value, A.IdentifierNode)
        )
        for node in function.body.statements
    )


class _Sharing:
    """Writes the functions that have one parameter for all overlapping ones."""

    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.names = FreshNames(program)
        self.made = {}

    def rewrite(self, node, function, overlaps, types):
        """Make ``node`` call the form of ``function`` for ``overlaps``."""
        replaced = {
            given.position: (overlap, given.path[overlap.depth :], given.pointer)
            for overlap in overlaps
            for given in overlap.given
            if given.position != overlap.container
        }
        key = id(function), tuple(
            (
                position,
                overlap.first,
                overlap.container,
                # Arrays of several lengths need a parameter each.
                repr(overlap.whole),
                *map(_shape, rest),
            ) for position, (overlap, rest, _pointer) in sorted(replaced.items())
        )
        if key not in self.made:
            self.made[key] = self._share(function, replaced, types)
        arguments = []
        for position, argument in enumerate(node.arguments):
            if position not in replaced:
                arguments.append(argument)
                continue
            overlap, rest, _pointer = replaced[position]
            if overlap.container is None and position == overlap.first:
                arguments.append(overlap.place)
            arguments += [
                _index_argument(step.value, types.get(step.value))
                for step in rest
                if _is_passed(step)
            ]
        node.function = node.name = A.IdentifierNode(self.made[key].name)
        node.arguments = node.args = arguments

    def _share(self, function, replaced, types):
        shared = clone(function)
        shared.name = self.names.fresh(f"{function.name}_overlapping")
        parameters, names, owners = [], [], {}
        for position, parameter in enumerate(shared.parameters):
            if position not in replaced:
                parameters.append(parameter)
                continue
            overlap, rest, pointer = replaced[position]
            if overlap.container is not None:
                owner = shared.parameters[overlap.container]
                _allow_writes(owner)
            elif overlap.first in owners:
                owner = owners[overlap.first]
            else:
                owner = owners[overlap.first] = self._whole(parameter, overlap.whole)
                parameters.append(owner)
            path = []
            for step in rest:
                if _is_passed(step):
                    index = A.ParameterNode(
                        self.names.fresh(f"{parameter.name}_index"),
                        _index_type(types.get(step.value)),
                    )
                    parameters.append(index)
                    step = _Step(_INDEX, A.IdentifierNode(index.name))
                path.append(step)
            place = _place(owner.name, path)
            if pointer:
                declared, place = parameter.param_type, A.UnaryOpNode("&", place)
            else:
                declared = A.ReferenceType(parameter.param_type)
            names.append(A.VariableNode(parameter.name, declared, place))
        shared.parameters = parameters
        shared.body.statements[:0] = names
        self._declare(function, shared)
        references = [n for n in names if isinstance(n.var_type, A.ReferenceType)]
        replace_references(
            self.program,
            self.target,
            shared,
            references,
            reserved_names=self.names.taken,
        )
        return shared

    def _whole(self, parameter, declared):
        """The parameter for the variable that several arguments are parts of."""
        name = self.names.fresh(f"{parameter.name}_owner")
        qualifiers = [] if isinstance(declared, A.PointerType) else ["inout", "thread"]
        return A.ParameterNode(name, clone(declared), qualifiers=qualifiers)

    def _declare(self, function, shared):
        """Put ``shared`` after ``function``."""
        for functions in (
            self.program.functions,
            *(stage.local_functions for stage in program_stages(self.program)),
        ):
            for position, declared in enumerate(functions or []):
                if declared is function:
                    functions.insert(position + 1, shared)
                    return


def _allow_writes(parameter):
    parameter.qualifiers = [
        "inout" if str(q).lower() == "in" else q
        for q in parameter.qualifiers
        if str(q).lower() != "const"
    ]


def _shape(step):
    return step.kind, literal_int(step.value) if step.kind == _INDEX else step.value


def _is_passed(step):
    return step.kind == _INDEX and literal_int(step.value) is None


def _index_type(found):
    signed = found is None or found.kind != "u"
    return A.PrimitiveType("int" if signed else "uint")


def _index_argument(index, found):
    """``index`` as the 32-bit integer that the function takes."""
    if found is None or found.bits == 32:
        return index
    return call(_index_type(found).name, [index])


def share_overlapping_references(program, target) -> int:
    """Call functions that have one reference where a call gives several to one variable; returns how many calls."""
    target = str(target or "").lower()
    if target in _REFERRING or not isinstance(program, A.ShaderNode):
        return 0
    count = 0
    sharing = None
    while True:
        functions = {}
        for function in iter_functions(program):
            if isinstance(function.body, A.BlockNode):
                functions.setdefault(function.name, []).append(function)
        several = {
            name
            for name, found in functions.items()
            if any(map(_has_references, found))
        }
        if not several or not any(
            isinstance(node, A.FunctionCallNode)
            and call_name(node) in several
            and any(_may_share(node, f) for f in functions[call_name(node)])
            for found in functions.values()
            for function in found
            for node in iter_subtree_nodes(function.body)
        ):
            return count
        calls = _Calls(program, target, functions)
        calls.run_program()
        if not calls.found:
            return count
        sharing = sharing or _Sharing(program, target)
        for found in calls.found:
            sharing.rewrite(*found)
        count += len(calls.found)
