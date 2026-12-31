"""Pointers that choose between the group arrays of a kernel.

A kernel that works in passes, such as a Stockham FFT or a merge sort, reads one threadgroup array, writes another,
and swaps the pointers to them. A target without pointers has to remember which array each pointer is into, and every
access asks for it:

.. code-block:: c

    threadgroup float2 a[64], b[64];
    threadgroup float2 *from = a, *to = b;
    ...
    to[i] = f(from[i], from[i + 32]);
    threadgroup float2* t = from; from = to; to = t;

:func:`join_group_arrays` declares the arrays that one pointer may point into as one, ``a_b[128]``, and writes ``b[i]``
as ``a_b[64 + i]``. Each pointer is then an index into the one array (:mod:`.memory_pointers`). A variable that is no
array, ``threadgroup float3 best;`` with ``c ? &best : a``, counts as an array of one element. Arrays that a pointer
never confuses keep their declaration, and so does one that a function takes as an array. So do all arrays of a program
that copies whole records through a cast pointer: the host states which elements of the source's array such a copy
reaches (``workgroup_access_assertions``).
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    function_body_nodes,
    program_function_nodes,
)
from .chosen_locals import _NULL, _as_int, _Function, _integer, _sum
from .declaration_scopes import FreshNames
from .hub_types import call_name
from .memory_places import TypeTable, literal_int
from .returned_pointers import TARGETS
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["join_group_arrays"]

_GROUP = frozenset({"threadgroup", "workgroup", "groupshared", "shared"})


def join_group_arrays(program, target) -> None:
    """Declare the group arrays that one pointer may point into as one array."""
    if str(target).lower() not in TARGETS:
        return
    functions = list(program_function_nodes(program))
    names = types = None
    for function in functions:
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        arrays, singles = _group_arrays(function)
        if len(arrays) + len(singles) < 2:
            continue
        if types is None:
            # The first candidate needs a program-wide check. A cast even
            # in a later function keeps every group array separate.
            if any(_casts_to_records(other) for other in functions):
                return
            types = TypeTable(program)
        if singles:
            both = {**arrays, **singles}
            groups = list(_chosen(_Function(function), both, types))
            chosen = {name for group in groups for name in group} & singles.keys()
            if chosen:
                _make_arrays(function, [singles[name] for name in chosen])
                arrays, _singles = _group_arrays(function)
        for group in _chosen(_Function(function), arrays, types):
            names = names or FreshNames(program)
            _Join(functions, function, [arrays[name] for name in group], names).write()


def _casts_to_records(function):
    """Whether ``function`` has a pointer to group memory cast to a pointer to a structure."""
    return any(
        isinstance(node, A.PointerReinterpretNode)
        and isinstance(node.target_type, A.PointerType)
        and isinstance(node.target_type.pointee_type, A.NamedType)
        and str(node.target_type.address_space).lower() in _GROUP
        for node in function_body_nodes(function)
    )


def _group_arrays(function):
    """Name -> declaration of the group arrays of ``function`` that can be a part of another array, and the same of
    the group variables that are no arrays."""
    arrays, singles, declared = {}, {}, []
    for node in function_body_nodes(function):
        if not isinstance(node, A.VariableNode):
            continue
        declared.append(node.name)
        if (
            not _GROUP & {str(word).lower() for word in node.qualifiers or []}
            or node.attributes
            or node.initial_value is not None
        ):
            continue
        if not isinstance(node.var_type, A.ArrayType):
            if not isinstance(node.var_type, (A.PointerType, A.ReferenceType)):
                singles[node.name] = node
        elif node.var_type.size is not None and not isinstance(
            node.var_type.element_type, A.ArrayType
        ):
            arrays[node.name] = node
    declared += [parameter.name for parameter in function.parameters or []]
    return tuple(
        {name: node for name, node in found.items() if declared.count(name) == 1}
        for found in (arrays, singles)
    )


def _make_arrays(function, variables):
    """Declare the ``variables`` of ``function`` as arrays of one element."""
    names = {variable.name for variable in variables}
    for variable in variables:
        variable.var_type = A.ArrayType(variable.var_type, _integer(1))

    def visit(holder):
        for field, key in child_slot_list(holder):
            node = get_child(holder, field, key)
            if isinstance(node, A.UnaryOpNode) and node.operator == "&":
                if getattr(node.operand, "name", None) in names:
                    # The array is a pointer to its element.
                    set_child(holder, field, key, node.operand)
                    continue
            if isinstance(node, A.IdentifierNode) and node.name in names:
                set_child(holder, field, key, A.ArrayAccessNode(node, _integer(0)))
            else:
                visit(node)

    visit(function.body)


def _chosen(function, arrays, types):
    """The lists of names in ``arrays`` that one pointer of ``function`` may point into, in the order declared."""
    pointers = [A.IdentifierNode(name) for name in function.pointers]
    pointers += [
        node
        for node in function.nodes
        if isinstance(node, A.TernaryOpNode) and function.origins(node) & arrays.keys()
    ]
    classes = []
    for pointer in pointers:
        group = function.reached(pointer) - {_NULL}
        if len(group) < 2 or not group <= arrays.keys():
            continue
        apart = []
        for other in classes:
            if other & group:
                group = group | other
            else:
                apart.append(other)
        classes = [*apart, group]
    for group in classes:
        declared = [arrays[name].var_type for name in group]
        kinds = {
            types.key(kind.element_type if isinstance(kind, A.ArrayType) else kind)
            for kind in declared
        }
        if len(kinds) == 1 and None not in kinds:
            yield [name for name in arrays if name in group]


def _length(size):
    if isinstance(size, A.ASTNode):
        value = literal_int(size)
        return copy.deepcopy(size) if value is None else _integer(value)
    return _integer(int(size))


class _Join:
    """One array for the ``arrays`` of ``function``."""

    def __init__(self, functions, function, arrays, names):
        self.functions, self.function, self.arrays = functions, function, arrays
        self.names = names
        self.offsets = {}
        self.length = _integer(0)
        for array in arrays:
            self.offsets[array.name] = self.length
            self.length = _sum(self.length, _length(array.var_type.size))

    def write(self):
        slots = [
            (node, field, key)
            for node in (self.function.body, *self.function.body.walk())
            for field, key in child_slot_list(node)
        ]
        if not all(self._fits(*slot) for slot in slots):
            return
        first = self.arrays[0]
        self.name = self.names.fresh("_".join(a.name for a in self.arrays[:3]))
        self._rewrite(self.function.body)
        self._drop_declarations(self.function.body)
        declared = A.ArrayType(first.var_type.element_type, self.length)
        self.function.body.statements.insert(
            0, A.VariableNode(self.name, declared, qualifiers=list(first.qualifiers))
        )

    def _array(self, node):
        """The name of the array that ``node`` is, or ``None``."""
        name = node.name if isinstance(node, A.IdentifierNode) else None
        return name if name in self.offsets else None

    def _element(self, node):
        """The name of the array whose element ``node`` is, or ``None``."""
        if isinstance(node, A.ArrayAccessNode):
            return self._array(node.array_expr)
        if isinstance(node, A.PointerAccessNode):
            return self._array(node.pointer_expr)
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return self._array(node.operand)
        return None

    def _fits(self, holder, field, key):
        """Whether the child of ``holder``, if it is one of the arrays, stands for a pointer to its first element."""
        if self._array(get_child(holder, field, key)) is None:
            return True
        if self._element(holder) is not None:
            return field != "index_expr"
        if isinstance(holder, A.FunctionCallNode):
            name = call_name(holder)
            return field != "function" and not any(
                len(function.parameters) > key
                and isinstance(function.parameters[key].param_type, A.ArrayType)
                for function in self.functions
                if function.name == name
            )
        if isinstance(holder, A.AssignmentNode):
            return field != "target"
        return isinstance(
            holder,
            (A.VariableNode, A.BinaryOpNode, A.TernaryOpNode, A.ArrayLiteralNode),
        )

    def _rewrite(self, holder):
        for field, key in child_slot_list(holder):
            node = get_child(holder, field, key)
            name = self._array(node)
            if name is not None:
                set_child(holder, field, key, A.UnaryOpNode("&", self._at(name)))
                continue
            name = self._element(node)
            if name is None:
                self._rewrite(node)
                continue
            index = getattr(node, "index_expr", None)
            if index is not None:
                self._rewrite(node)
                index = node.index_expr
            element = self._at(name, index)
            if isinstance(node, A.PointerAccessNode):
                element = A.MemberAccessNode(element, node.member)
            set_child(holder, field, key, element)

    def _at(self, name, index=None):
        """The element ``index`` of the array ``name``."""
        place = copy.deepcopy(self.offsets[name])
        if index is not None:
            place = index if literal_int(place) == 0 else _sum(place, _as_int(index))
        return A.ArrayAccessNode(A.IdentifierNode(self.name), place)

    def _drop_declarations(self, block):
        for field, key in reversed(child_slot_list(block)):
            node = get_child(block, field, key)
            if any(node is array for array in self.arrays):
                getattr(block, field).pop(key)
            else:
                self._drop_declarations(node)
