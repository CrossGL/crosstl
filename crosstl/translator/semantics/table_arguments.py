"""Local tables of different lengths that functions take as pointers.

.. code-block:: c

    float sum(float x, const thread float* values, int count);
    ... sum(x, small, 25) + sum(x, large, 29)

C++ passes an array as the address of its first element, whatever its length is. A target without pointers passes the
array itself, whose length is part of its type, and the generators write one function for all calls. So they refused the
call with the shorter table and a table declared without its length, ``constexpr float small[] = {...}``, and WGSL took
the address of a constant, which it does not have.

:func:`pass_tables_by_value` writes the lengths and declares such a parameter as an array of any size where its function only indexes it, or
hands it to a function that does. :mod:`.unsized_parameters` then writes one copy of the function for each length. A
function whose calls all pass arrays of one written length keeps its form.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .. import ast as A
from .binding_constants import _ConstantTable, _Unresolved
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import child_slots, get_child
from .scoped_walk import ScopedWalker

__all__ = ["pass_tables_by_value"]

_TARGETS = frozenset(
    {"directx", "hlsl", "opengl", "glsl", "webgl", "wgsl", "slang", "rust"}
)
_SPIRV = frozenset({"vulkan", "spirv"})
_ADDRESS_OF_VARIABLES = frozenset({"wgsl"})
_WRITES = frozenset({"out", "inout"})
_RETURN_THROUGH_ARGUMENTS = frozenset({"modf", "frexp", "sincos"})
# What a call passes on from a parameter of its own function.
_HANDED_ON = "handed on"


def pass_tables_by_value(program, target) -> int:
    """Declare the pointers to whole local arrays as arrays; returns how many parameters changed."""
    target = str(target or "").lower()
    if target not in _TARGETS | _SPIRV or not isinstance(program, A.ShaderNode):
        return 0
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
        _write_lengths(function)
    if target in _SPIRV:
        return 0
    structures = {structure.name for structure in iter_structs(program)}
    tables = {
        (name, index): _Table(parameter)
        for name, group in functions.items()
        if len(group) == 1 and group[0].body is not None
        if not group[0].generic_params
        for index, parameter in enumerate(group[0].parameters or [])
        if _is_private_pointer(parameter, structures)
    }
    if not tables:
        return 0
    for (name, _index), table in tables.items():
        table.read_uses(functions[name][0], tables, functions)
    _spread_writes(tables)
    _Calls(program, functions, tables).run_program()
    changed = 0
    for group in _groups(tables):
        arrays = [array for table in group for array in table.arrays]
        # Where one of the pointers has to stay a pointer, all those it is handed to or comes from stay pointers too.
        if all(table.known for table in group) and _needs_copies(arrays, target):
            changed += len(group)
            for table in group:
                table.declare()
    return changed


def _needs_copies(arrays, target):
    """Whether ``target`` has no form for a pointer to any of ``arrays`` that serves every call."""
    return len({array.length for array in arrays}) > 1 or (
        target in _ADDRESS_OF_VARIABLES and any(array.constant for array in arrays)
    )


def _write_lengths(function):
    """Give each array of ``function`` that is used as a pointer the length of its initializer."""
    unsized, pointers = [], set()
    stack = [] if function.body is None else [(function.body, None, None)]
    while stack:
        node, parent, grandparent = stack.pop()
        if isinstance(node, A.VariableNode) and _counts_elements(node):
            unsized.append(node)
        elif isinstance(node, A.IdentifierNode):
            indexed = isinstance(parent, A.ArrayAccessNode) and (
                parent.array_expr is node
            )
            if not indexed or _takes_address(grandparent):
                pointers.add(node.name)
        stack.extend(
            (child, node, parent)
            for child in (get_child(node, *slot) for slot in child_slots(node))
            if isinstance(child, A.ASTNode)
        )
    for variable in unsized:
        if variable.name in pointers:
            count = len(variable.initial_value.elements)
            variable.var_type = variable.vtype = A.ArrayType(
                variable.var_type.element_type,
                A.LiteralNode(count, A.PrimitiveType("int")),
            )


def _counts_elements(variable):
    """Whether ``variable`` is an array without a length whose initializer has one entry for each element."""
    declared, value = variable.var_type, variable.initial_value
    return (
        isinstance(declared, A.ArrayType)
        and declared.size is None
        and isinstance(value, A.ArrayLiteralNode)
        and bool(value.elements)
        and (
            isinstance(declared.element_type, (A.PrimitiveType, A.VectorType))
            or all(isinstance(e, A.ArrayLiteralNode) for e in value.elements)
        )
    )


def _takes_address(node):
    return isinstance(node, A.UnaryOpNode) and node.operator == "&"


def _is_private_pointer(parameter, structures):
    found = parameter.param_type
    return (
        isinstance(found, A.PointerType)
        and str(getattr(found, "address_space", None) or "thread") == "thread"
        and (
            isinstance(found.pointee_type, (A.PrimitiveType, A.VectorType))
            or getattr(found.pointee_type, "name", None) in structures
        )
        and not parameter.attributes
        and parameter.default_value is None
    )


class _Array(NamedTuple):
    """An array that a call passes."""

    length: Any
    constant: bool


class _Table:
    """A pointer parameter, what its function does with it and what the calls pass."""

    def __init__(self, parameter):
        self.parameter = parameter
        self.known = True
        self.written = False
        self.arrays = []
        # Each call that writes the array as ``&array[0]``, with the position of the argument.
        self.addresses = []
        # The parameters this one is handed to.
        self.handed = set()

    def read_uses(self, function, tables, functions):
        """Note whether the function indexes the pointer only, and whether it writes through it."""
        name = self.parameter.name
        stack = [(function.body, None, None)]
        while stack:
            node, parent, grandparent = stack.pop()
            if getattr(node, "name", None) == name and not isinstance(
                node, A.IdentifierNode
            ):
                self.known = False  # A local of this name hides the parameter.
                return
            if isinstance(node, A.IdentifierNode) and node.name == name:
                self._read_use(node, parent, grandparent, tables)
            stack.extend(
                (child, node, parent)
                for child in (get_child(node, *slot) for slot in child_slots(node))
                if isinstance(child, A.ASTNode)
            )
            self.written |= _writes_through(node, name, functions)

    def _read_use(self, node, parent, grandparent, tables):
        if isinstance(parent, A.ArrayAccessNode) and parent.array_expr is node:
            if _takes_address(grandparent):
                self.known = False
            return
        if isinstance(parent, A.FunctionCallNode) and parent.function is not node:
            places = [i for i, a in enumerate(parent.arguments or []) if a is node]
            keys = {(call_name(parent), place) for place in places}
            if keys and keys <= set(tables):
                self.handed |= keys
                return
        self.known = False

    def declare(self):
        parameter = self.parameter
        parameter.param_type = parameter.vtype = A.ArrayType(
            parameter.param_type.pointee_type, None
        )
        parameter.qualifiers = [
            q for q in parameter.qualifiers or [] if str(q) not in ("const", "thread")
        ]
        if self.written:
            parameter.qualifiers.append("inout")
        for call, index in self.addresses:
            call.arguments[index] = _whole_array(call.arguments[index])


def _whole_array(node):
    """The array of ``&array[0]``, or ``node``."""
    place = node.operand if isinstance(node, A.UnaryOpNode) else None
    if (
        isinstance(place, A.ArrayAccessNode)
        and node.operator == "&"
        and isinstance(place.index_expr, A.LiteralNode)
        and str(place.index_expr.value) == "0"
    ):
        return place.array_expr
    return node


def _root(node):
    while isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
        node = (
            node.array_expr
            if isinstance(node, A.ArrayAccessNode)
            else getattr(node, "object_expr", None)
            or getattr(node, "vector_expr", None)
        )
    return node


def _writes_through(node, name, functions):
    """Whether ``node`` itself changes an element of the array ``name``."""
    if isinstance(node, A.AssignmentNode):
        places = [node.target]
    elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
        places = [node.operand]
    elif isinstance(node, A.FunctionCallNode):
        group = functions.get(call_name(node))
        places = [
            argument
            for index, argument in enumerate(node.arguments or [])
            if not isinstance(argument, A.IdentifierNode)
            and (group is None or any(_may_write(f, index) for f in group))
            and _is_place(argument)
        ]
        # A function of the target reads its arguments, except for the ones that return a value through one.
        if group is None and call_name(node) not in _RETURN_THROUGH_ARGUMENTS:
            places = []
    else:
        return False
    return any(
        isinstance(root := _root(place), A.IdentifierNode) and root.name == name
        for place in places
    )


def _is_place(node):
    return isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode))


def _may_write(function, index):
    parameters = function.parameters or []
    return index < len(parameters) and bool(
        _WRITES & {str(q) for q in parameters[index].qualifiers or []}
    )


class _Calls(ScopedWalker):
    """Collects the arrays that the calls pass for each pointer of ``tables``."""

    def __init__(self, program, functions, tables):
        self.constants = {
            id(constant.const_type)
            for constant in getattr(program, "constants", None) or []
            if getattr(constant, "const_type", None) is not None
        }
        super().__init__(program)
        self.tables = tables
        self.lengths = _ConstantTable(program)
        self.functions = functions

    def declare(self, node):
        found = node.var_type
        if isinstance(found, A.ArrayType) and "const" in {
            str(q) for q in node.qualifiers or []
        }:
            self.constants.add(id(found))
        super().declare(node)

    def visit(self, node):
        name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
        arguments = [_whole_array(a) for a in getattr(node, "arguments", None) or []]
        passed = {
            index: self.tables[name, index]
            for index in range(len(arguments))
            if (name, index) in self.tables
        }
        if not passed:
            return
        writes = any(table.written for table in passed.values()) or any(
            _may_write(self.functions[name][0], index)
            for index in range(len(arguments))
        )
        roots = [getattr(_root(argument), "name", None) for argument in arguments]
        for index, table in passed.items():
            argument = arguments[index]
            array = self._array(argument, table)
            own = argument is node.arguments[index]
            if array == _HANDED_ON and own:
                continue
            if not isinstance(array, _Array) or (
                writes and roots.count(roots[index]) > 1
            ):
                table.known = False
                continue
            table.arrays.append(array)
            if not own:
                table.addresses.append((node, index))

    def _array(self, argument, table):
        if not isinstance(argument, (A.IdentifierNode, A.MemberAccessNode)):
            return None
        found = self.scope.node_type(argument)
        if any(found is other.parameter.param_type for other in self.tables.values()):
            return _HANDED_ON
        if not isinstance(found, A.ArrayType) or repr(found.element_type) != repr(
            table.parameter.param_type.pointee_type
        ):
            return None
        length = self._length(found.size)
        return length and _Array(length, id(found) in self.constants)

    def _length(self, size):
        if size is None or isinstance(size, int):
            return size
        try:
            return self.lengths.evaluate(size)
        except _Unresolved:
            return None


def _spread_writes(tables):
    """Mark the pointers that are handed to a function that writes through them."""
    changed = True
    while changed:
        changed = False
        for table in tables.values():
            if not table.written and any(tables[key].written for key in table.handed):
                table.written = changed = True


def _groups(tables):
    """The pointers of ``tables``, each together with those that it is handed to or comes from."""
    neighbours = {key: set(table.handed) for key, table in tables.items()}
    for key, table in tables.items():
        for other in table.handed:
            neighbours[other].add(key)
    seen = set()
    for key in tables:
        group, pending = [], [key]
        while pending:
            other = pending.pop()
            if other not in seen:
                seen.add(other)
                group.append(tables[other])
                pending.extend(neighbours[other])
        if group:
            yield group
