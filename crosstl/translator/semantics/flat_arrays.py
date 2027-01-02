"""Arrays of arrays whose elements a pointer walks, as one array.

``&m[0][0]`` points to the first element of ``float m[2][3]``, and a program that keeps or passes that pointer reads all
six elements through it: C lays the rows out one after the other, and a Metal ``thread float (*rows)[3]`` is such a
pointer here. A target without pointers indexes the array the pointer is into, and that is the first row alone:
``m[0][4]`` is outside of it, and a helper that got a copy of the row wrote the rest nowhere.

:func:`flatten_walked_arrays` declares such an array, or a member that is one, with one length, and writes ``m[i][j]``
as ``m[i * 3 + j]``. The arrays it is copied to, and the parameters that take it as a whole, follow. A pointer that
only reads the first row by literal indices leaves the array as it is, and one that may go on is refused where the
array is used in a way this cannot write.

A pointer that is given rows of ``m`` and something else, as in ``p = c ? m[1] : z``, needs the array too: the variables
that such a pointer may point into become one array (:mod:`.chosen_locals`). A pointer to rows of ``m`` alone is an
index of the row, and leaves the array as it is, unless the program compares it with another pointer into ``m`` or
subtracts one, as the loop ``for (p = m[1]; p != m[1] + 3; ++p)`` does: one index says which of them is the first.
"""

from __future__ import annotations

from collections import Counter
from math import prod

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_structs
from .memory_places import literal_int, pointee_type
from .pointer_comparisons import (
    compare_addresses,
    compared_values,
    is_sum,
    pointer_names,
)
from .returned_pointers import TARGETS
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import program_stages
from .static_locals import zero_value

__all__ = ["WalkedArrayError", "flatten_walked_arrays"]

_TYPE_FIELDS = ("var_type", "param_type", "const_type", "member_type")
_STEPS = frozenset({"&", "++", "--"})
_VALUE_FIELDS = ("initial_value", "value", "default_value")
# A shared variable with another qualifier is declared for the host.
_OWN_MEMORY = frozenset(
    {
        "const",
        "constant",
        "groupshared",
        "private",
        "shared",
        "static",
        "thread",
        "threadgroup",
        "workgroup",
    }
)


class WalkedArrayError(TranslationDiagnostic):
    """A pointer that may go on past the first row of an array of arrays that has to stay one."""

    code = f"{CODE_PREFIX}walked-array"


def flatten_walked_arrays(program, target) -> None:
    """Give each array of arrays of ``program`` that a pointer to its first element walks a single length.

    Two addresses in one array compare as indices then (:func:`.pointer_comparisons.compare_addresses`).
    """
    if str(target or "").lower() in TARGETS and isinstance(program, A.ShaderNode):
        _Arrays(program).flatten(target)
        compare_addresses(program)


class _Array:
    """The variable, parameter or member ``declaration``, an array of arrays of the lengths ``sizes``."""

    def __init__(self, declaration, field, sizes):
        self.declaration, self.field, self.sizes = declaration, field, sizes
        self.walked = self.kept = False
        self.linked = []  # The arrays it is copied to or from, or passed for.
        self.uses = (
            []
        )  # ``(holder, field, key)`` of each ``m[i][j]``, and of each ``m[i]`` given for a pointer.

    def value(self):
        """The field of the declaration that holds its value, and the value."""
        for field in _VALUE_FIELDS:
            value = getattr(self.declaration, field, None)
            if value is not None:
                return field, value
        return None, None

    def link(self, other):
        """Give this array and ``other``, which one statement names as a whole, the same form."""
        if other is None or other.sizes != self.sizes:
            self.kept = True
        else:
            self.linked.append(other)
            other.linked.append(self)

    def flatten(self):
        declared = _element(getattr(self.declaration, self.field))
        length = _integer(prod(self.sizes))
        set_child(self.declaration, self.field, None, A.ArrayType(declared, length))
        _field, value = self.value()
        if isinstance(value, A.ArrayLiteralNode):
            value.elements[:] = _elements(value, self.sizes, declared)

    def flatten_use(self, holder, field, key):
        """Write an element, or the pointer to the first element of a row."""
        node = get_child(holder, field, key)
        root, indices = _indexed(node)
        element = A.ArrayAccessNode(root, _flat_index(indices, self.sizes))
        if len(indices) < len(self.sizes):
            element = A.UnaryOpNode("&", element)
        set_child(holder, field, key, element)


def _element(declared):
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return declared


def _nested_array(declaration):
    """The :class:`_Array` that ``declaration`` declares, or ``None``."""
    for field in _TYPE_FIELDS:
        declared = getattr(declaration, field, None)
        sizes = []
        while isinstance(declared, A.ArrayType):
            sizes.append(literal_int(declared.size))
            declared = declared.element_type
        if len(sizes) > 1 and all(sizes):
            return _Array(declaration, field, sizes)
    return None


def _integer(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _indexed(node):
    """``(m, [i, j])`` of ``m[i][j]``."""
    indices = []
    while isinstance(node, A.ArrayAccessNode):
        indices.insert(0, node.index_expr)
        node = node.array_expr
    return node, indices


def _flat_index(indices, sizes):
    """The index in an array of one length of the element ``indices`` of one of the lengths ``sizes``."""
    total, constant = None, 0
    for position, index in enumerate(indices):
        stride, number = prod(sizes[position + 1 :]), literal_int(index)
        if number is not None:
            constant += number * stride
            continue
        term = call("int", [index])
        if stride != 1:
            term = A.BinaryOpNode(term, "*", _integer(stride))
        total = term if total is None else A.BinaryOpNode(total, "+", term)
    if total is None:
        return _integer(constant)
    return A.BinaryOpNode(total, "+", _integer(constant)) if constant else total


def _elements(value, sizes, element):
    """The elements of the initializer ``value`` of an array of the lengths ``sizes``, or ``None``.

    The ones it leaves out are zero.
    """
    if not isinstance(value, A.ArrayLiteralNode) or len(value.elements) > sizes[0]:
        return None
    if not value.elements:
        return []
    if len(sizes) == 1:
        rows = [[item] for item in value.elements]
    else:
        rows = [_elements(row, sizes[1:], element) for row in value.elements]
    if None in rows:
        return None
    length, elements = prod(sizes[1:]), []
    rows += [[]] * (sizes[0] - len(rows))
    for row in rows:
        zeros = [zero_value(element) for _missing in range(length - len(row))]
        if None in zeros:
            return None
        elements += [*row, *zeros]
    return elements


def _stays_in_row(function, name, length):
    """Whether ``function`` reads the pointer ``name`` only at literal indices of the first ``length`` elements."""
    nodes = list(function_body_nodes(function))
    mentions = [
        node
        for node in nodes
        if isinstance(node, A.IdentifierNode) and node.name == name
    ]
    within = 0
    for node in nodes:
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            within += any(node.operand is mention for mention in mentions)
        elif isinstance(node, A.ArrayAccessNode):
            index = literal_int(node.index_expr)
            if index is not None and 0 <= index < length:
                within += any(node.array_expr is mention for mention in mentions)
    return within == len(mentions)


def _pointers(function):
    """The local pointers of ``function``, each with the values it is given."""
    given = {}
    nodes = list(function_body_nodes(function))
    for node in nodes:
        if isinstance(node, A.VariableNode) and pointee_type(node, "var_type"):
            value = node.initial_value
            given.setdefault(node.name, []).extend([] if value is None else [value])
    for node in nodes:
        if isinstance(node, A.AssignmentNode) and node.operator == "=":
            name = getattr(node.target, "name", None)
            if name in given:
                given[name].append(node.value)
    return given


class _Arrays:
    """The arrays of arrays of a program, with what is done with each."""

    def __init__(self, program):
        self.found = []
        self.functions = {}
        functions = program_function_nodes(program)
        for function in functions:
            self.functions.setdefault(function.name, []).append(function)
        self.members = self._members(program)
        shared = {}
        for scope in (program, *program_stages(program)):
            for field in ("constants", "global_variables", "local_variables"):
                for node in getattr(scope, field, None) or []:
                    self._declare_shared(node, shared)
        self.parameters = (
            {}
        )  # The array that each parameter takes, by the parameter's id.
        scopes = [self._scope(function, shared) for function in functions]
        # All members, shared declarations, parameters and locals have been
        # seen. Only their nested arrays can acquire a use in the next walk.
        if not self.found:
            return
        bodies = [
            (function, names, _pointers(function))
            for function, names in zip(functions, scopes)
            if isinstance(getattr(function, "body", None), A.BlockNode)
        ]
        # The names of the parameters that a function compares with another pointer, by the function's id.
        self.compared = {id(function): set() for function in functions}
        known = -1
        while known != (known := sum(map(len, self.compared.values()))):
            for function, self.names, self.pointers in bodies:
                self._compare(function)
        for self.function, self.names, self.pointers in bodies:
            self._read(self.function.body, None)

    def _members(self, program):
        """The arrays that the members of the structures are, by name: a use does not tell which structure it is of."""
        declared = {}
        for struct in iter_structs(program):
            for member in getattr(struct, "members", None) or []:
                array = _nested_array(member)
                if array is not None:
                    self.found.append(array)
                    array.kept = (
                        not isinstance(struct, A.StructNode)
                        or bool(member.attributes)
                        or array.value()[1] is not None
                    )
                declared.setdefault(member.name, []).append(array)
        members = {}
        for name, arrays in declared.items():
            nested = [array for array in arrays if array]
            if nested:
                members[name] = nested[0]
                for array in arrays[1:]:
                    nested[0].link(array)
        return members

    def _declare(self, declaration, names):
        array = names[declaration.name] = _nested_array(declaration)
        if array is not None:
            self.found.append(array)
            _field, value = array.value()
            element = _element(getattr(declaration, array.field))
            array.kept = not (
                value is None
                or isinstance(value, A.IdentifierNode)
                or _elements(value, array.sizes, element) is not None
            )
        return array

    def _declare_shared(self, node, shared):
        array = self._declare(node, shared)
        qualifiers = {str(name).lower() for name in getattr(node, "qualifiers", [])}
        if array and (
            qualifiers - _OWN_MEMORY
            or getattr(node, "attributes", None)
            or isinstance(array.value()[1], A.IdentifierNode)
        ):
            array.kept = True

    def _scope(self, function, shared):
        """The arrays that the names in ``function`` stand for, by name."""
        names = dict(shared)
        parameters = list(function.parameters or [])
        for parameter in parameters:
            array = self._declare(parameter, names)
            self.parameters[id(parameter)] = array
            if array and len(self.functions[function.name]) > 1:
                array.kept = True
        if isinstance(getattr(function, "body", None), A.BlockNode):
            local = [
                node
                for node in function_body_nodes(function)
                if isinstance(node, A.VariableNode)
            ]
            used = Counter(node.name for node in (*parameters, *local))
            for node in local:
                outer = names.get(node.name)
                array = self._declare(node, names)
                if used[node.name] > 1:
                    for shadowed in filter(None, (outer, array)):
                        shadowed.kept = True
        return names

    def _compare(self, function):
        """Take note of the arrays and parameters that ``function`` compares pointers into, itself or in a callee."""
        parameters = pointer_names(function) - self.pointers.keys()
        compared = [
            side
            for pair in compared_values(function)
            if all(self._is_pointer(side, parameters) for side in pair)
            and not all(isinstance(side, A.ArrayAccessNode) for side in pair)
            for side in pair
        ]
        for node in function_body_nodes(function):
            if isinstance(node, A.FunctionCallNode):
                for callee in self.functions.get(call_name(node), ()):
                    taken = self.compared[id(callee)]
                    compared += [
                        argument
                        for parameter, argument in zip(
                            callee.parameters or [], node.arguments or []
                        )
                        if parameter.name in taken
                    ]
        for root in self._pointed(compared):
            array = self._array_of(root)
            if array is not None:
                array.walked = True
            elif getattr(root, "name", None) in parameters:
                self.compared[id(function)].add(root.name)

    def _is_pointer(self, node, parameters):
        """Whether ``node`` is a pointer or a row of an array, which C reads as the pointer to its first element."""
        if isinstance(node, A.TernaryOpNode):
            return self._is_pointer(node.true_expr, parameters)
        if is_sum(node):
            left, right = (
                self._is_pointer(side, parameters) for side in (node.left, node.right)
            )
            return left != right
        if isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
            return node.operator == "&" or self._is_pointer(node.operand, parameters)
        root, indices = _indexed(node)
        array = self._array_of(root)
        if array is not None:
            return 0 < len(indices) < len(array.sizes)
        name = getattr(root, "name", None)
        return not indices and (name in self.pointers or name in parameters)

    def _pointed(self, pointers):
        """The variables, parameters and members that ``pointers`` may point into."""
        met, open_ = set(), list(pointers)
        while open_:
            node = open_.pop()
            if isinstance(node, A.TernaryOpNode):
                open_ += [node.true_expr, node.false_expr]
            elif isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
                open_.append(node.operand)
            elif is_sum(node):
                open_ += [node.left, node.right]
            else:
                root, _indices = _indexed(node)
                name = getattr(root, "name", None)
                if isinstance(root, A.IdentifierNode) and name in self.pointers:
                    if name not in met:
                        met.add(name)
                        open_ += self.pointers[name]
                else:
                    yield root

    def _array_of(self, root):
        if isinstance(root, A.IdentifierNode):
            return self.names.get(root.name)
        if isinstance(root, A.MemberAccessNode):
            return self.members.get(root.member)
        return None

    def _read(self, node, parent):
        self._read_values(node)
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                if self._is_row_address(node, child):
                    child = child.operand.array_expr
                    set_child(node, field, key, child)
                self._read_slot(node, field, key, child, parent)

    def _is_row_address(self, holder, node):
        """Whether ``node``, which ``holder`` gives a pointer, is ``&m[i][0]``: the row ``m[i]``."""
        if not (
            isinstance(node, A.UnaryOpNode)
            and node.operator == "&"
            and isinstance(node.operand, A.ArrayAccessNode)
            and isinstance(holder, (A.TernaryOpNode, A.VariableNode, A.AssignmentNode))
        ):
            return False
        root, indices = _indexed(node.operand)
        array = self._array_of(root)
        return (
            isinstance(root, A.IdentifierNode)
            and array is not None
            and len(indices) == len(array.sizes) > 1
            and literal_int(node.operand.index_expr) == 0
            and any(literal_int(index) != 0 for index in indices)
        )

    def _read_slot(self, holder, field, key, child, parent):
        root, indices = _indexed(child)
        array = self._array_of(root)
        if array is None:
            self._read(child, holder)
            return
        accesses = []
        while child is not root:
            accesses.append((child, len(indices) - len(accesses)))
            child = child.array_expr
        for access, brackets in accesses:
            if brackets > len(array.sizes):
                holder, field, key, parent = access, "array_expr", None, holder
        self._use(array, holder, field, key, indices[: len(array.sizes)], parent)
        for access, _brackets in accesses:
            self._read_slot(access, "index_expr", None, access.index_expr, None)
        if not isinstance(root, A.IdentifierNode):
            self._read(root, None)

    def _read_values(self, node):
        """Keep what gets its elements from anything but a whole array: parameters, and members of written values."""
        arguments = getattr(node, "arguments", None)
        if isinstance(node, A.FunctionCallNode):
            for function in self.functions.get(call_name(node), ()):
                for parameter, argument in zip(function.parameters or [], arguments):
                    taken = self.parameters.get(id(parameter))
                    root, indices = _indexed(argument)
                    if taken and (indices or self._array_of(root) is None):
                        taken.kept = True
        if not self.members:
            return
        built = arguments if isinstance(node, A.ConstructorNode) else None
        if isinstance(node, A.FunctionCallNode) and not self.functions.get(
            call_name(node)
        ):
            built = arguments
        if isinstance(node, A.ArrayLiteralNode):
            built = node.elements
        values = [_indexed(value) for value in built or ()]
        if any(isinstance(value, A.ArrayLiteralNode) for value, _indices in values):
            for array in self.members.values():
                array.kept = True

    def _use(self, array, holder, field, key, indices, parent):
        if len(indices) == len(array.sizes):
            array.uses.append((holder, field, key))
            if (
                isinstance(holder, A.UnaryOpNode)
                and holder.operator == "&"
                and all(literal_int(index) == 0 for index in indices)
            ):
                array.walked |= self._walks(holder, parent, array.sizes[-1])
            return
        if isinstance(holder, A.FunctionCallNode) and field in ("arguments", "args"):
            self._pass(array, holder, field, key, indices)
        elif indices and is_sum(holder):
            array.uses.append((holder, field, key))
        elif indices:
            pointer = self._pointer_given(holder, parent)
            if pointer is None:
                array.kept = True
            else:
                array.uses.append((holder, field, key))
                array.walked |= len(self._roots(pointer)) > 1
        elif isinstance(holder, A.VariableNode):
            array.link(self.names.get(holder.name))
        elif isinstance(holder, A.AssignmentNode) and holder.operator == "=":
            for side in (holder.target, holder.value):
                root, brackets = _indexed(side)
                array.link(None if brackets else self._array_of(root))
        else:
            array.kept = True

    def _pointer_given(self, holder, parent):
        """What the pointer that gets a row, a child of ``holder``, may be given: its name or a choice."""
        choice = holder if isinstance(holder, A.TernaryOpNode) else None
        if choice is not None:
            holder = parent
        if isinstance(holder, A.VariableNode):
            named = holder
        elif isinstance(holder, A.AssignmentNode) and holder.operator == "=":
            named = holder.target
        else:
            return choice if isinstance(holder, A.FunctionCallNode) else None
        name = getattr(named, "name", None)
        return A.IdentifierNode(name) if name in self.pointers else None

    def _roots(self, pointer):
        """The names of what ``pointer`` may point into, with others for null and what has no name."""
        found, met, open_ = set(), set(), [pointer]
        while open_:
            node = open_.pop()
            if isinstance(node, A.TernaryOpNode):
                open_ += [node.true_expr, node.false_expr]
            elif isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
                open_.append(node.operand)
            elif isinstance(node, A.BinaryOpNode):
                open_.append(node.left)
            else:
                root, _indices = _indexed(node)
                name = getattr(root, "name", None)
                if name not in self.pointers:
                    found.add(name)
                elif name not in met:
                    met.add(name)
                    open_ += self.pointers[name]
        return found

    def _walks(self, address, parent, length):
        """Whether the pointer ``address``, a child of ``parent``, may reach more than ``length`` elements."""
        if isinstance(parent, A.FunctionCallNode):
            named = self.functions.get(call_name(parent), [])
            for function in named:
                for parameter, argument in zip(function.parameters, parent.arguments):
                    if argument is address and not _stays_in_row(
                        function, parameter.name, length
                    ):
                        return True
            return False
        if isinstance(parent, A.VariableNode):
            return not _stays_in_row(self.function, parent.name, length)
        return not (isinstance(parent, A.UnaryOpNode) and parent.operator == "*")

    def _pass(self, array, node, field, key, indices):
        """Take note of a call that gets ``array``, or a row of it."""
        named = self.functions.get(call_name(node), [])
        parameters = list(named[0].parameters or []) if len(named) == 1 else []
        parameter = parameters[key] if key < len(parameters) else None
        if indices and isinstance(
            getattr(parameter, "param_type", None), A.PointerType
        ):
            array.uses.append((node, field, key))
        elif parameter is None or indices:
            array.kept |= call_name(node) != "sizeof" or bool(indices)
        else:
            array.link(self.parameters.get(id(parameter)))

    def flatten(self, target):
        """Write the arrays that a pointer walks, with those that have to have the same form."""
        reached = set()
        for array in self.found:
            if not array.walked or id(array) in reached:
                continue
            group, open_ = [], [array]
            while open_:
                member = open_.pop()
                if id(member) not in reached:
                    reached.add(id(member))
                    group.append(member)
                    open_.extend(member.linked)
            if any(member.kept for member in group):
                rows = "".join(f"[{size}]" for size in array.sizes)
                raise WalkedArrayError(
                    f"a pointer to the first element of '{array.declaration.name}{rows}' may go on past its first row, "
                    f"which {target} output can only write for an array of one length, and the array is used in a way "
                    "that needs its rows; pass the array itself, or a pointer to each row",
                    target=target,
                )
            # An index that uses an array itself is written before the element it is the index of.
            for member in group:
                for use in reversed(member.uses):
                    member.flatten_use(*use)
            for member in group:
                member.flatten()
