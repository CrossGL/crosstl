"""Metal pointers to arrays, such as ``device float (*rows)[4]``, as pointers to their elements.

MSL is based on C++14: ``rows + 1`` moves by a whole array, and ``rows[i][j]`` is the element ``i * 4 + j`` counted
from the first one. CrossGL has no type for such a pointer, and ``device float* rows[4]``, which the declarator used
to become, is four separate pointers.

:func:`lower_array_pointers` runs once over the parsed unit, before any type is mapped. It declares each such
parameter and local as a pointer to the element and writes the extents into the arithmetic:

- ``rows[i][j]``, ``(*rows)[j]`` and ``(*(rows + i))[j]`` become ``rows[i * 4 + j]``. Where the row may be negative,
  because the pointer was moved or is a helper's parameter, the row stays an addition to the pointer,
  ``(rows + i * 4)[j]``: joined with an unsigned ``j``, a negative row would wrap at 32 bits.
- ``rows + i``, ``rows += i`` and ``rows++`` move by ``i * 4`` elements, and ``&rows[i]`` is ``rows + i * 4``.
- a row used as a value decays to a pointer to its first element. A reference to one, ``device float (&row)[4] =
  rows[i]``, is that pointer too.

The same applies to a buffer parameter with several extents, ``device float m[][4] [[buffer(0)]]``, which C++ adjusts
to such a pointer. An argument for one of these parameters becomes the element pointer too, ``&grid[0][0]`` for a
two-dimensional array.

A pointer to three-component vectors that a cast makes from other memory points to rows too (see
:mod:`.vector_pointers`): with ``q = (device float3*)d``, ``q[i]`` is ``float3(q[i * 4], q[i * 4 + 1], q[i * 4 + 2])``,
and ``q[i] = v`` stores three elements. A function that is given such a pointer is copied for it (see
:mod:`.vector_view_functions`).

What cannot be written this way raises :class:`MetalArrayPointerError`.
"""

from __future__ import annotations

import copy
import re
from typing import NamedTuple

from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    MethodCallNode,
    PostfixOpNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .vector_pointers import (
    cast_vector,
    component_lanes,
    pointer_vector,
    scalar_view_names,
)
from .vector_view_functions import VectorViewFunctions, scalar_pointers

__all__ = ["MetalArrayPointerError", "lower_array_pointers"]

_STEPS = {"++": "+=", "--": "-="}
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})
_STATEMENT_LISTS = frozenset({"body", "statements", "if_body", "else_body"})
_NOT_CHILDREN = frozenset({"parent", "source_location", "declaration_source_location"})


class MetalArrayPointerError(ValueError):
    """A use of a Metal pointer to an array that has no element pointer form, in a function or as a member."""

    project_diagnostic_code = "project.translate.metal-array-pointer"
    missing_capabilities = ("crossgl.array-pointer",)

    def __init__(self, owner, reason):
        self.owner = owner
        super().__init__(
            f"Metal declaration '{owner}' uses a pointer to an array in a way that cannot be represented: {reason}"
        )


class _Rows:
    """An expression that designates arrays: a pointer to one, or (``is_array``) one array itself.

    ``base`` points to elements, ``offsets`` are the element counts to add to it, and ``extents`` are those of the
    array. ``vector`` is the vector a row starts with, when the source type is a vector and not an array.
    """

    def __init__(
        self, base, offsets, extents, *, is_array=False, forward=False, vector=None
    ):
        self.base = base
        self.offsets = tuple(offsets)
        self.extents = tuple(extents)
        self.is_array = is_array
        self.forward = forward
        self.vector = vector

    @property
    def is_vector(self):
        return self.is_array and self.vector is not None

    def moved(self, offset, extents=None, *, is_array=False):
        offsets = self.offsets if offset is None else (*self.offsets, offset)
        extents = self.extents if extents is None else extents
        return _Rows(
            self.base,
            offsets,
            extents,
            is_array=is_array,
            forward=self.forward,
            vector=self.vector,
        )

    def value(self):
        """The row as a value: the vector it starts with, else the pointer to its first element."""
        if not self.is_vector:
            return self.pointer()
        return self.vector.value([self.element(str(lane)) for lane in range(3)])

    def pointer(self):
        """The pointer to the first element."""
        node = self.base
        for offset in self.offsets:
            node = BinaryOpNode(node, "+", offset)
        return node

    def element(self, index):
        """The element ``index`` places after the first one."""
        if not self.offsets:
            return ArrayAccessNode(self.base, index)
        if self.forward or str(index).isdigit():
            for offset in reversed(self.offsets):
                index = offset if index == "0" else BinaryOpNode(offset, "+", index)
            return ArrayAccessNode(self.base, index)
        return ArrayAccessNode(self.pointer(), index)


def _key(extents):
    return tuple(repr(extent) for extent in extents)


def _scaled(count, extents):
    """``count`` arrays of ``extents``, in elements; ``None`` for none."""
    if str(count) == "0":
        return None
    factors = [str(extent) for extent in extents]
    if all(factor.isdigit() for factor in factors):
        size = 1
        for factor in factors:
            size *= int(factor)
        if str(count).isdigit():
            return str(int(count) * size)
        return count if size == 1 else BinaryOpNode(count, "*", str(size))
    for extent in extents:
        count = extent if str(count) == "1" else BinaryOpNode(count, "*", extent)
    return count


def _children(node):
    for field, value in vars(node).items():
        if field not in _NOT_CHILDREN and (
            isinstance(value, (list, tuple, dict)) or hasattr(value, "__dict__")
        ):
            yield field, value


def _nodes(root):
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen or isinstance(node, type):
            continue
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif hasattr(node, "__dict__"):
            yield node
            stack.extend(value for _field, value in _children(node))


def _is_declaration(node):
    return isinstance(node, VariableNode) and bool(str(node.vtype or "").strip())


def _grouped(node, suffix):
    return (
        getattr(node, "declarator_type_suffix_grouped", False)
        and getattr(node, "declarator_type_suffix", "") == suffix
        and bool(getattr(node, "array_sizes", None))
    )


def _is_buffer(param):
    return any(
        str(getattr(attribute, "name", "")) == "buffer"
        for attribute in param.attributes or []
    )


def _pointed_extents(node, *, parameter=False):
    """The extents of the array that ``node`` declares a pointer to, else ``None``."""
    if _grouped(node, "*"):
        return tuple(node.array_sizes)
    sizes = getattr(node, "array_sizes", None) or ()
    if (
        parameter
        and len(sizes) > 1
        and not getattr(node, "declarator_type_suffix", "")
        and _is_buffer(node)
    ):
        return tuple(sizes[1:])
    return None


class _FunctionRows:
    """Rewrites the array pointers of one function."""

    def __init__(
        self,
        function,
        signatures,
        global_arrays,
        member_arrays,
        copies=None,
        views=(),
    ):
        self.function = function
        self.copies = (
            copies  # the functions copied for arguments that point to other types
        )
        # The parameters and locals that have to point to scalars, whatever they are set to here.
        self.scalar_names = frozenset(views)
        self.signatures = signatures
        self.global_arrays = global_arrays
        self.member_arrays = member_arrays
        self.rows = {}
        self.arrays = {}
        self.done = {}
        # The rows and lanes of each swizzle of several components, by the id of its node, which ``done`` keeps.
        self.swizzles = {}

    def refuse(self, reason):
        return MetalArrayPointerError(self.function.name, reason)

    def run(self):
        moved = self.moved_names()
        names = {}
        for node in _nodes([self.function.params, self.function.body]):
            if _is_declaration(node):
                names[node.name] = names.get(node.name, 0) + 1
        self.declared = names
        self.find_vector_pointers()
        self.arrays.update(
            (name, sizes)
            for name, sizes in self.global_arrays.items()
            if name not in names
        )
        for param in self.function.params or []:
            if param.name in self.views:
                vector = self.vectors[param.name]
                self.declare(param, vector.extents, vector=vector)
                continue
            extents = _pointed_extents(param, parameter=True)
            if extents is None:
                self.record_array(param)
                continue
            forward = param.name not in moved and _is_buffer(param)
            self.declare(param, extents, forward=forward)
        self.function.body = self.statements(self.function.body)

    def find_vector_pointers(self):
        """Note which local pointers to vectors are views of other memory."""
        nodes = list(_nodes([self.function.params, self.function.body]))
        self.vectors = {}
        self.vector_qualifiers = {}
        for node in nodes:
            if _is_declaration(node) and not getattr(node, "array_sizes", None):
                vector = pointer_vector(node.vtype, node.qualifiers)
                if vector is not None:
                    self.vectors[node.name] = vector
                    self.vector_qualifiers[node.name] = list(node.qualifiers)
        self.views = scalar_view_names(nodes, self.vectors, self.scalar_names)

    def moved_names(self):
        moved = set()
        for node in _nodes(self.function.body):
            target = None
            if isinstance(node, AssignmentNode):
                target = node.left
            elif isinstance(node, (PostfixOpNode, UnaryOpNode)) and node.op in _STEPS:
                target = node.operand
            if isinstance(target, VariableNode) and not _is_declaration(target):
                moved.add(target.name)
        return moved

    def record_array(self, node):
        sizes = getattr(node, "array_sizes", None)
        if sizes and self.declared.get(node.name) == 1:
            self.arrays[node.name] = tuple(sizes)

    def declare(self, node, extents, *, is_array=False, forward=False, vector=None):
        if self.declared.get(node.name) != 1:
            raise self.refuse(f"another variable is also named '{node.name}'")
        if any(extent is None or str(extent).strip() == "" for extent in extents):
            raise self.refuse(f"'{node.name}' has an array without a size")
        if vector is not None:
            node.vtype = f"{vector.scalar}*"
        elif not str(node.vtype).endswith("*"):
            node.vtype = f"{str(node.vtype).rstrip('&').rstrip()}*"
        node.array_sizes = []
        node.declarator_type_suffix = "*"
        node.declarator_type_suffix_grouped = False
        reference = VariableNode("", node.name)
        self.rows[node.name] = _Rows(
            reference,
            (),
            extents,
            is_array=is_array,
            forward=forward,
            vector=vector,
        )

    def statements(self, nodes):
        if not isinstance(nodes, (list, tuple)):
            return self.statement(nodes)
        if id(nodes) not in self.done:
            result = [self.statement(node) for node in nodes]
            if isinstance(nodes, list):
                nodes[:] = result
                result = nodes
            self.done[id(nodes)] = (nodes, result)
        return self.done[id(nodes)][1]

    def statement(self, node):
        if isinstance(node, BinaryOpNode) and node.op == ",":
            node.left = self.statement(node.left)
            node.right = self.statement(node.right)
            return node
        if isinstance(node, (PostfixOpNode, UnaryOpNode)) and node.op in _STEPS:
            target = self.visit(node.operand)
            if isinstance(target, _Rows):
                step = _scaled("1", target.extents)
                if not target.is_array:
                    return AssignmentNode(target.pointer(), step, _STEPS[node.op])
                raise self.refuse(f"'{node.op}' on a whole row")
        if isinstance(node, AssignmentNode) and not _is_declaration(node.left):
            stores = self.vector_stores(node)
            if stores is not None:
                return stores
        return self.value(node)

    def vector_stores(self, node):
        """The assignment of several components of a row, element by element, or ``None`` for another assignment."""
        target, lanes = self.visit(node.left), range(3)
        if isinstance(node.left, MemberAccessNode):
            swizzle = self.swizzles.get(id(node.left))
            if swizzle is None:
                return None
            target, lanes = swizzle
        if not isinstance(target, _Rows) or not target.is_vector:
            return None
        self.check_repeatable(target)
        value = self.value(node.right)
        name = "stored_components"
        while name in self.declared:
            name += "_"
        elements = [target.element(str(lane)) for lane in lanes]
        temporary = VariableNode(f"{target.vector.scalar}{len(elements)}", name)
        if node.operator != "=":
            read = target.vector.value(elements)
            value = BinaryOpNode(read, node.operator[:-1], value)
        stores = [AssignmentNode(temporary, value)]
        stores += [
            AssignmentNode(
                element, MemberAccessNode(VariableNode("", name), "xyz"[index])
            )
            for index, element in enumerate(elements)
        ]
        return BlockNode(stores)

    def check_repeatable(self, rows):
        """Refuse ``rows`` whose index changes something, because each component evaluates it again."""
        for node in _nodes([rows.base, rows.offsets]):
            if isinstance(node, FunctionCallNode):
                name = str(getattr(node.name, "name", node.name))
                repeatable = name not in self.signatures or self.signatures[name].pure
            elif isinstance(node, (PostfixOpNode, UnaryOpNode)):
                repeatable = node.op not in _STEPS
            else:
                repeatable = not isinstance(node, (AssignmentNode, MethodCallNode))
            if not repeatable:
                raise self.refuse("the index of a vector has effects of its own")

    def value(self, node):
        node = self.visit(node)
        return self.row_value(node) if isinstance(node, _Rows) else node

    def row_value(self, rows):
        if rows.is_vector:
            self.check_repeatable(rows)
        return rows.value()

    def visit(self, node):
        if isinstance(node, VariableNode) and not _is_declaration(node):
            rows = self.rows.get(node.name)
            # The base of a rewritten expression already counts elements, also when its call visits it again.
            return node if rows is None or rows.base is node else rows
        if isinstance(node, (list, tuple, dict)):
            return self.container(node)
        if not hasattr(node, "__dict__") or isinstance(node, type):
            return node
        if id(node) not in self.done:
            # The original node is kept beside its result, so that its id is not used again.
            self.done[id(node)] = (node, self.rewrite(node))
        return self.done[id(node)][1]

    def container(self, node):
        if id(node) in self.done:
            return self.done[id(node)][1]
        if isinstance(node, dict):
            for name, value in node.items():
                node[name] = self.value(value)
            result = node
        elif isinstance(node, list):
            node[:] = [self.value(value) for value in node]
            result = node
        else:
            result = tuple(self.value(value) for value in node)
        self.done[id(node)] = (node, result)
        return result

    def rewrite(self, node):
        if _is_declaration(node):
            return self.declaration(node)
        if isinstance(node, AssignmentNode):
            return self.assignment(node)
        if isinstance(node, ArrayAccessNode):
            return self.subscript(node)
        if isinstance(node, UnaryOpNode):
            return self.unary(node)
        if isinstance(node, PostfixOpNode):
            node.operand = self.visit(node.operand)
            if isinstance(node.operand, _Rows):
                raise self.refuse(f"the value of '{node.op}' on it is used")
            return node
        if isinstance(node, BinaryOpNode):
            return self.binary(node)
        if isinstance(node, CastNode):
            return self.cast(node)
        if isinstance(node, TernaryOpNode):
            return self.selection(node)
        if isinstance(node, FunctionCallNode):
            self.check_call(node)
        if isinstance(node, MemberAccessNode):
            return self.member(node)
        for field, value in list(_children(node)):
            if field in _STATEMENT_LISTS or field == "update":
                setattr(node, field, self.statements(value))
            elif field in ("if_chain", "else_if_chain"):
                setattr(node, field, [self.branch(entry) for entry in value])
            else:
                setattr(node, field, self.value(value))
        return node

    def member(self, node):
        rows = self.visit(node.object)
        if not isinstance(rows, _Rows):
            node.object = rows
            return node
        if getattr(node, "is_pointer", False) and not rows.is_array:
            rows = rows.moved(None, is_array=True)
        lanes = component_lanes(node.member) if rows.is_vector else None
        if lanes is None:
            raise self.refuse(f"member '{node.member}' of an array")
        if len(lanes) > 1:
            self.check_repeatable(rows)
            self.swizzles[id(node)] = (rows, lanes)
        return rows.vector.value([rows.element(str(lane)) for lane in lanes])

    def branch(self, entry):
        if not isinstance(entry, tuple) or len(entry) != 2:
            return self.value(entry)
        condition, body = entry
        return (self.value(condition), self.statements(body))

    def declaration(self, node):
        value = getattr(node, "value", None)
        if value is not None:
            node.value = self.initialized(node, value)
        elif _pointed_extents(node) is not None:
            self.declare(node, _pointed_extents(node))
        elif node.name in self.views:
            vector = self.vectors[node.name]
            self.declare(node, vector.extents, vector=vector)
        else:
            self.record_array(node)
        return node

    def initialized(self, target, value):
        """Declare ``target`` and return its initial value."""
        extents = _pointed_extents(target)
        if extents is not None:
            value = self.rows_value(value, extents)
            self.declare(target, extents)
            return value
        if target.name in self.views:
            vector = self.vectors[target.name]
            value = self.vector_pointer(value, vector)
            self.declare(target, vector.extents, vector=vector)
            return value
        value = self.visit(value)
        if not isinstance(value, _Rows):
            self.record_array(target)
            return value
        if _grouped(target, "&"):
            if not value.is_array or _key(value.extents) != _key(target.array_sizes):
                raise self.refuse(f"'{target.name}' refers to another array type")
            self.declare(target, value.extents, is_array=True)
        elif value.is_vector:
            if "&" in str(target.vtype):
                raise self.refuse(f"'{target.name}' refers to a vector in it")
        elif "auto" in str(target.vtype) and "&" not in str(target.vtype):
            if not value.is_array:
                self.declare(target, value.extents, vector=value.vector)
            elif len(value.extents) > 1:
                self.declare(target, value.extents[1:])
        elif "*" not in str(target.vtype):
            raise self.refuse(f"'{target.name}' is not a pointer to one")
        elif value.vector is not None and not value.is_array:
            return self.view(value)
        return self.row_value(value)

    def assignment(self, node):
        if _is_declaration(node.left):
            node.right = self.initialized(node.left, node.right)
            return node
        node.left = self.visit(node.left)
        if not isinstance(node.left, _Rows):
            node.right = self.value(node.right)
            return node
        rows = node.left
        node.left = rows.pointer()
        if rows.is_array or rows.offsets or not isinstance(node.left, VariableNode):
            raise self.refuse("an assignment to a whole array")
        if node.operator == "=" and rows.vector is not None:
            node.right = self.vector_pointer(node.right, rows.vector)
        elif node.operator == "=":
            node.right = self.rows_value(node.right, rows.extents)
        elif node.operator in _STEPS.values():
            node.right = _scaled(self.value(node.right), rows.extents) or "0"
        else:
            raise self.refuse(f"'{node.operator}' on it")
        return node

    def rows_value(self, node, extents):
        """The element pointer for ``node``, which must point to arrays of ``extents``."""
        value = self.declared_rows(node) or self.visit(node)
        if isinstance(value, _Rows):
            pointed = value.extents[1:] if value.is_array else value.extents
            if _key(pointed) == _key(extents):
                return value.pointer()
        elif str(getattr(value, "name", value)) == "nullptr":
            return value
        raise self.refuse("its value is not known to point to arrays of that size")

    def declared_rows(self, node):
        """The rows that ``node`` names or points to in an array the source declares, or ``None``.

        CrossGL has that array too, so only a pointer to its rows is written with its first element.
        """
        if isinstance(node, (VariableNode, MemberAccessNode)):
            if isinstance(node, MemberAccessNode):
                sizes = self.member_arrays.get(node.member)
                first = self.value(node) if sizes else node
            else:
                sizes = None if node.name in self.rows else self.arrays.get(node.name)
                first = VariableNode("", node.name)
            if not sizes:
                return None
            for _size in sizes:
                first = ArrayAccessNode(first, "0")
            return _Rows(UnaryOpNode("&", first), (), sizes, is_array=True)
        if isinstance(node, UnaryOpNode) and node.op == "&":
            rows = self.declared_rows(node.operand)
            return rows.moved(None) if rows and rows.is_array else None
        if isinstance(node, ArrayAccessNode):
            rows, index = self.declared_rows(node.array), node.index
        elif isinstance(node, BinaryOpNode) and node.op in ("+", "-"):
            rows, index = self.declared_rows(node.left), node.right
        else:
            return None
        if rows is None:
            return None
        extents = rows.extents[1:] if rows.is_array else rows.extents
        if not extents:
            return None
        offset = _scaled(self.value(index), extents)
        if offset is not None and getattr(node, "op", "+") == "-":
            offset = UnaryOpNode("-", offset)
        return rows.moved(offset, extents, is_array=isinstance(node, ArrayAccessNode))

    def vector_pointer(self, node, vector, qualifiers=None):
        """The scalar pointer for ``node``, a pointer to the vectors of ``vector``."""
        value = self.visit(node)
        if isinstance(value, _Rows):
            if value.vector == vector and not value.is_array:
                return value.pointer()
            raise self.refuse("it is set to a pointer to another type")
        if str(getattr(value, "name", value)) == "nullptr":
            return value
        return CastNode(
            f"{vector.scalar}*",
            value,
            qualifiers=qualifiers or self.view_qualifiers(node),
        )

    def view_qualifiers(self, node):
        """The qualifiers of the pointer that a value of the source's own vector pointer type has."""
        for source in _nodes(node):
            name = getattr(source, "name", None)
            if name in self.vectors:
                return self.vector_qualifiers[name]
        raise self.refuse("its address space is not known")

    def view(self, rows):
        """``rows`` as the vector pointer of the source."""
        prefix = "packed_" if rows.vector.packed else ""
        qualifiers = next(
            (
                list(node.qualifiers)
                for node in _nodes(rows.base)
                if isinstance(node, CastNode)
            ),
            None,
        ) or self.vector_qualifiers.get(getattr(rows.base, "name", None))
        if qualifiers is None:
            raise self.refuse("its address space is not known")
        return CastNode(
            f"{prefix}{rows.vector.scalar}3*", rows.pointer(), qualifiers=qualifiers
        )

    def subscript(self, node):
        array = self.visit(node.array)
        index = self.value(node.index)
        if not isinstance(array, _Rows):
            node.array = array
            node.index = index
            return node
        if not array.is_array:
            return array.moved(_scaled(index, array.extents), is_array=True)
        rest = array.extents[1:]
        if not rest:
            return array.element(index)
        return array.moved(_scaled(index, rest), rest, is_array=True)

    def unary(self, node):
        operand = self.visit(node.operand)
        if not isinstance(operand, _Rows):
            node.operand = operand
            return node
        if operand.is_vector and node.op not in ("&", *_STEPS):
            node.operand = self.row_value(operand)
            return node
        if node.op == "*":
            if not operand.is_array:
                return operand.moved(None, is_array=True)
            rest = operand.extents[1:]
            return (
                operand.moved(None, rest, is_array=True)
                if rest
                else operand.element("0")
            )
        if node.op == "&" and operand.is_array:
            return operand.moved(None)
        if node.op == "!":
            node.operand = operand.pointer()
            return node
        raise self.refuse(f"the value of '{node.op}' on it is used")

    def binary(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        left = self.row_value(left) if getattr(left, "is_vector", False) else left
        right = self.row_value(right) if getattr(right, "is_vector", False) else right
        if not isinstance(left, _Rows) and not isinstance(right, _Rows):
            node.left, node.right = left, right
            return node
        if isinstance(left, _Rows) and isinstance(right, _Rows):
            if node.op == "-" and not (left.is_array or right.is_array):
                size = _scaled("1", left.extents)
                distance = BinaryOpNode(left.pointer(), "-", right.pointer())
                return BinaryOpNode(distance, "/", size)
        elif node.op in ("+", "-"):
            if not isinstance(left, _Rows):
                left, right = right, left
                if node.op == "-":
                    raise self.refuse("it is subtracted from a number")
            extents = left.extents[1:] if left.is_array else left.extents
            count = _scaled(right, extents)
            if count is not None and node.op == "-":
                count = UnaryOpNode("-", count)
                left = left.moved(None, is_array=left.is_array)
                left.forward = False
            rows = left.moved(count, extents)
            return rows if extents else rows.pointer()
        if node.op not in _COMPARISONS and node.op != ",":
            raise self.refuse(f"'{node.op}' on it")
        node.left = left.pointer() if isinstance(left, _Rows) else left
        node.right = right.pointer() if isinstance(right, _Rows) else right
        return node

    def cast(self, node):
        extents = getattr(node, "array_pointer_extents", None)
        vector = cast_vector(node, self.vectors)
        node.expression = self.value(node.expression)
        if vector is not None:
            node.target_type = f"{vector.scalar}*"
            return _Rows(node, (), vector.extents, vector=vector)
        if not extents:
            return node
        node.array_pointer_extents = None
        return _Rows(node, (), extents)

    def selection(self, node):
        node.condition = self.value(node.condition)
        choices = [self.visit(node.true_expr), self.visit(node.false_expr)]
        choices = [
            self.row_value(choice) if getattr(choice, "is_vector", False) else choice
            for choice in choices
        ]
        rows = [choice for choice in choices if isinstance(choice, _Rows)]
        node.true_expr, node.false_expr = (
            choice.pointer() if isinstance(choice, _Rows) else choice
            for choice in choices
        )
        if not rows:
            return node
        extents = {
            _key(row.extents[1:] if row.is_array else row.extents) for row in rows
        }
        if len(rows) != 2 or len(extents) != 1:
            raise self.refuse("a selection between different pointers")
        pointed = rows[0].extents[1:] if rows[0].is_array else rows[0].extents
        if rows[0].vector != rows[1].vector:
            raise self.refuse("a selection between different pointers")
        return _Rows(node, (), pointed, vector=rows[0].vector) if pointed else node

    def check_call(self, node):
        name = getattr(node.name, "name", node.name)
        if name in ("sizeof", "alignof"):
            if any(isinstance(self.visit(arg), _Rows) for arg in node.args or []):
                raise self.refuse(f"'{name}' of an array")
            return
        signature = self.signatures.get(str(name), _NO_SIGNATURE)
        row_parameters, array_parameters = signature.rows, signature.arrays
        scalars, views = self.copies.scalar_parameters(str(name)), {}
        for position, argument in enumerate(node.args or []):
            if position in scalars:
                node.args[position] = self.vector_pointer(argument, *scalars[position])
                continue
            extents = row_parameters.get(position)
            if extents is not None:
                node.args[position] = self.rows_value(argument, extents)
                continue
            value = self.visit(argument)
            if not isinstance(value, _Rows):
                continue
            if position in array_parameters:
                raise self.refuse(f"it is passed to '{name}' as a whole array")
            if value.vector is not None and not value.is_array:
                views[position] = value
            elif value.vector is not None and position in signature.references:
                raise self.refuse(f"'{name}' takes a reference to a vector in it")
        copied = views and self.copies.copy_name(
            str(name), {position: value.vector for position, value in views.items()}
        )
        for position, value in views.items():
            node.args[position] = value.pointer() if copied else self.view(value)
        if copied:
            node.name = copied


class _Signature(NamedTuple):
    """What the functions of one name declare: the parameters every overload has as pointers to the same arrays, those
    that are arrays, those that refer to memory, and whether all of them only compute a value from values.
    """

    rows: dict
    arrays: set
    references: set
    pure: bool


_NO_SIGNATURE = _Signature({}, set(), set(), True)


def _signature(function):
    rows, arrays, references, pure = {}, set(), set(), True
    for position, param in enumerate(function.params or []):
        extents = _pointed_extents(param, parameter=True)
        if extents is not None:
            rows[position] = extents
        elif getattr(param, "array_sizes", None):
            arrays.add(position)
        elif "&" in str(param.vtype) and "const" not in (param.qualifiers or ()):
            references.add(position)
        # MSL has no writable globals: a function changes something only through what it is given.
        pure &= not re.search(
            r"[*&]|texture|imageblock|mesh<|\bout\b", str(param.vtype)
        )
    return _Signature(rows, arrays, references, pure)


def _signatures(functions):
    signatures = {}
    for function in functions:
        found = _signature(function)
        known = signatures.get(function.name)
        if known is not None:
            rows = {
                position: extents
                for position, extents in found.rows.items()
                if position in known.rows
                and _key(known.rows[position]) == _key(extents)
            }
            found = _Signature(
                rows,
                found.arrays | known.arrays,
                found.references | known.references,
                found.pure and known.pure,
            )
        signatures[function.name] = found
    return signatures


def _uses_array_pointers(function, signatures):
    if any(
        _pointed_extents(param, parameter=True) is not None
        for param in function.params or []
    ):
        return True
    return any(
        (_is_declaration(node) and _pointed_extents(node) is not None)
        or getattr(node, "array_pointer_extents", None)
        or (
            isinstance(node, CastNode)
            and pointer_vector(node.target_type, node.qualifiers) is not None
        )
        or (
            isinstance(node, FunctionCallNode)
            and signatures.get(
                str(getattr(node.name, "name", node.name)), _NO_SIGNATURE
            ).rows
        )
        for node in _nodes(function.body)
    )


def lower_array_pointers(ast):
    """Write the pointers to arrays of every function in ``ast`` as pointers to elements."""
    member_sizes = {}
    for struct in getattr(ast, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            if _grouped(member, "*"):
                raise MetalArrayPointerError(
                    struct.name, f"it is the type of the member '{member.name}'"
                )
            sizes = tuple(getattr(member, "array_sizes", None) or ())
            member_sizes.setdefault(getattr(member, "name", None), set()).add(sizes)
    functions = [node for node in _nodes(ast) if isinstance(node, FunctionNode)]
    signatures = _signatures(functions)
    selected = [
        function for function in functions if _uses_array_pointers(function, signatures)
    ]
    global_arrays = {}
    for node in getattr(ast, "global_variables", None) or []:
        variable = node.left if isinstance(node, AssignmentNode) else node
        if getattr(variable, "array_sizes", None) and isinstance(
            variable, VariableNode
        ):
            global_arrays[variable.name] = tuple(variable.array_sizes)
    # A use names the member alone, so all structures that have one of that name have to agree.
    member_arrays = {
        name: next(iter(sizes))
        for name, sizes in member_sizes.items()
        if len(sizes) == 1 and len(next(iter(sizes))) > 1
    }
    scalars = scalar_pointers(functions, _nodes)
    if scalars:
        # A use of such a vector that has no form with scalars leaves the buffer as the source declares it.
        listed = list(ast.functions)
        chosen = _with_scalars(functions, selected, scalars)
        sources = [copy.deepcopy(vars(function)) for function in chosen]
        try:
            _rewrite(ast, chosen, signatures, global_arrays, member_arrays, scalars)
            return
        except MetalArrayPointerError:
            for function, source in zip(chosen, sources):
                vars(function).update(source)
            ast.functions[:] = listed
    _rewrite(ast, selected, signatures, global_arrays, member_arrays, {})


def _with_scalars(functions, selected, scalars):
    """``selected`` with the functions that have a pointer of ``scalars`` and those that call one that has."""
    names = {function.name for function in functions if id(function) in scalars}
    known = {id(function) for function in selected}.union(scalars)
    return [
        function
        for function in functions
        if id(function) in known
        or any(
            isinstance(node, FunctionCallNode)
            and str(getattr(node.name, "name", node.name)) in names
            for node in _nodes(function.body)
        )
    ]


def _rewrite(ast, functions, signatures, global_arrays, member_arrays, scalars):
    copies = VectorViewFunctions(ast, scalars)
    if functions and copies.parameters:
        copies.keep_sources()
    waiting = [(function, scalars.get(id(function), ())) for function in functions]
    while waiting:
        for function, views in waiting:
            _FunctionRows(
                function, signatures, global_arrays, member_arrays, copies, views
            ).run()
        waiting, copies.waiting = copies.waiting, []
