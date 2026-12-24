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
two-dimensional array. What cannot be written this way raises :class:`MetalArrayPointerError`.
"""

from __future__ import annotations

from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    PostfixOpNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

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
    array.
    """

    def __init__(self, base, offsets, extents, *, is_array=False, forward=False):
        self.base = base
        self.offsets = tuple(offsets)
        self.extents = tuple(extents)
        self.is_array = is_array
        self.forward = forward

    def moved(self, offset, extents=None, *, is_array=False):
        offsets = self.offsets if offset is None else (*self.offsets, offset)
        extents = self.extents if extents is None else extents
        return _Rows(
            self.base, offsets, extents, is_array=is_array, forward=self.forward
        )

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

    def __init__(self, function, signatures, global_arrays):
        self.function = function
        self.signatures = signatures
        self.global_arrays = global_arrays
        self.rows = {}
        self.arrays = {}
        self.done = {}

    def refuse(self, reason):
        return MetalArrayPointerError(self.function.name, reason)

    def run(self):
        moved = self.moved_names()
        names = {}
        for node in _nodes([self.function.params, self.function.body]):
            if _is_declaration(node):
                names[node.name] = names.get(node.name, 0) + 1
        self.declared = names
        self.arrays.update(
            (name, sizes)
            for name, sizes in self.global_arrays.items()
            if name not in names
        )
        for param in self.function.params or []:
            extents = _pointed_extents(param, parameter=True)
            if extents is None:
                self.record_array(param)
                continue
            forward = param.name not in moved and _is_buffer(param)
            self.declare(param, extents, forward=forward)
        self.function.body = self.statements(self.function.body)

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

    def declare(self, node, extents, *, is_array=False, forward=False):
        if self.declared.get(node.name) != 1:
            raise self.refuse(f"another variable is also named '{node.name}'")
        if any(extent is None or str(extent).strip() == "" for extent in extents):
            raise self.refuse(f"'{node.name}' has an array without a size")
        if not str(node.vtype).endswith("*"):
            node.vtype = f"{str(node.vtype).rstrip('&').rstrip()}*"
        node.array_sizes = []
        node.declarator_type_suffix = "*"
        node.declarator_type_suffix_grouped = False
        reference = VariableNode("", node.name)
        self.rows[node.name] = _Rows(
            reference, (), extents, is_array=is_array, forward=forward
        )

    def statements(self, nodes):
        if not isinstance(nodes, (list, tuple)):
            return self.statement(nodes)
        if id(nodes) not in self.done:
            result = [self.statement(node) for node in nodes]
            if isinstance(nodes, list):
                nodes[:] = result
                result = nodes
            self.done[id(nodes)] = result
        return self.done[id(nodes)]

    def statement(self, node):
        if isinstance(node, BinaryOpNode) and node.op == ",":
            node.left = self.statement(node.left)
            node.right = self.statement(node.right)
            return node
        if isinstance(node, (PostfixOpNode, UnaryOpNode)) and node.op in _STEPS:
            target = self.visit(node.operand)
            if isinstance(target, _Rows):
                step = _scaled("1", target.extents)
                return AssignmentNode(target.pointer(), step, _STEPS[node.op])
        return self.value(node)

    def value(self, node):
        node = self.visit(node)
        return node.pointer() if isinstance(node, _Rows) else node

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
            return self.done[id(node)]
        if isinstance(node, dict):
            for name, value in node.items():
                node[name] = self.value(value)
            result = node
        elif isinstance(node, list):
            node[:] = [self.value(value) for value in node]
            result = node
        else:
            result = tuple(self.value(value) for value in node)
        self.done[id(node)] = result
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
            node.object = self.visit(node.object)
            if isinstance(node.object, _Rows):
                raise self.refuse(f"member '{node.member}' of an array")
            return node
        for field, value in list(_children(node)):
            if field in _STATEMENT_LISTS or field == "update":
                setattr(node, field, self.statements(value))
            elif field in ("if_chain", "else_if_chain"):
                setattr(node, field, [self.branch(entry) for entry in value])
            else:
                setattr(node, field, self.value(value))
        return node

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
        value = self.visit(value)
        if not isinstance(value, _Rows):
            self.record_array(target)
            return value
        if _grouped(target, "&"):
            if not value.is_array or _key(value.extents) != _key(target.array_sizes):
                raise self.refuse(f"'{target.name}' refers to another array type")
            self.declare(target, value.extents, is_array=True)
        elif "auto" in str(target.vtype) and "&" not in str(target.vtype):
            if not value.is_array:
                self.declare(target, value.extents)
            elif len(value.extents) > 1:
                self.declare(target, value.extents[1:])
        elif "*" not in str(target.vtype):
            raise self.refuse(f"'{target.name}' is not a pointer to one")
        return value.pointer()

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
        if node.operator == "=":
            node.right = self.rows_value(node.right, rows.extents)
        elif node.operator in _STEPS.values():
            node.right = _scaled(self.value(node.right), rows.extents) or "0"
        else:
            raise self.refuse(f"'{node.operator}' on it")
        return node

    def rows_value(self, node, extents):
        """The element pointer for ``node``, which must point to arrays of ``extents``."""
        name = getattr(node, "name", None)
        address = isinstance(node, UnaryOpNode) and node.op == "&"
        if address:
            name = getattr(node.operand, "name", None)
        if name in self.arrays and name not in self.rows:
            sizes = self.arrays[name]
            pointed = sizes if address else sizes[1:]
            if _key(pointed) == _key(extents):
                first = VariableNode("", name)
                for _size in sizes:
                    first = ArrayAccessNode(first, "0")
                return UnaryOpNode("&", first)
        value = self.visit(node)
        if isinstance(value, _Rows):
            pointed = value.extents[1:] if value.is_array else value.extents
            if _key(pointed) == _key(extents):
                return value.pointer()
        elif str(getattr(value, "name", value)) == "nullptr":
            return value
        raise self.refuse("its value is not known to point to arrays of that size")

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
        node.expression = self.value(node.expression)
        if not extents:
            return node
        node.array_pointer_extents = None
        return _Rows(node, (), extents)

    def selection(self, node):
        node.condition = self.value(node.condition)
        choices = [self.visit(node.true_expr), self.visit(node.false_expr)]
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
        return _Rows(node, (), pointed) if pointed else node

    def check_call(self, node):
        name = getattr(node.name, "name", node.name)
        if name in ("sizeof", "alignof"):
            if any(isinstance(self.visit(arg), _Rows) for arg in node.args or []):
                raise self.refuse(f"'{name}' of an array")
            return
        row_parameters, array_parameters = self.signatures.get(str(name), ({}, ()))
        for position, argument in enumerate(node.args or []):
            extents = row_parameters.get(position)
            if extents is not None:
                node.args[position] = self.rows_value(argument, extents)
            elif position in array_parameters and isinstance(
                self.visit(argument), _Rows
            ):
                raise self.refuse(f"it is passed to '{name}' as a whole array")


def _signatures(functions):
    """By function name: the parameters that every overload declares as an array pointer, and those that are arrays."""
    signatures = {}
    for function in functions:
        rows, arrays = {}, set()
        for position, param in enumerate(function.params or []):
            extents = _pointed_extents(param, parameter=True)
            if extents is not None:
                rows[position] = extents
            elif getattr(param, "array_sizes", None):
                arrays.add(position)
        if function.name in signatures:
            known, known_arrays = signatures[function.name]
            rows = {
                position: extents
                for position, extents in rows.items()
                if position in known and _key(known[position]) == _key(extents)
            }
            arrays |= known_arrays
        signatures[function.name] = (rows, arrays)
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
            isinstance(node, FunctionCallNode)
            and signatures.get(str(getattr(node.name, "name", node.name)), ({},))[0]
        )
        for node in _nodes(function.body)
    )


def lower_array_pointers(ast):
    """Write the pointers to arrays of every function in ``ast`` as pointers to elements."""
    for struct in getattr(ast, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            if _grouped(member, "*"):
                raise MetalArrayPointerError(
                    struct.name, f"it is the type of the member '{member.name}'"
                )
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
    for function in selected:
        _FunctionRows(function, signatures, global_arrays).run()
