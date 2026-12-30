"""Slang's pointers to device memory, written as buffer references.

.. code-block:: slang

    struct Node { float2 v; Node* next; };
    [[vk::push_constant]] ConstantBuffer<Params> params;  // struct Params { Node* head; }

A Slang ``T*`` (``Ptr<T>``) is the 64-bit address of a ``T`` in device memory, whose members lie as in a C structure.
CrossGL has such addresses already, the buffer references of :mod:`.buffer_references`, so each pointee gets a block of
one member, ``@buffer_reference @buffer_layout(scalar) struct cgl_pointer_Node { Node value; }``, and

* ``p->x`` reads ``p.value.x``, ``*p`` reads ``p.value`` and ``p[i]`` reads ``(p + i).value``;
* ``&p[i]`` is ``p + i``, and the address of a member is the address of its structure plus the member's offset;
* ``nullptr`` is the address 0, and pointers compare as 64-bit integers.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .device_addresses import _Layouts
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .type_aliases import resolve_type_aliases

__all__ = [
    "DevicePointerError",
    "declare_block",
    "reference_block",
    "write_pointers_as_references",
]

_PREFIX = "cgl_pointer_"
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})
_LANES = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}


class DevicePointerError(TranslationDiagnostic):
    """A use of a device pointer that has no form in CrossGL."""

    code = f"{CODE_PREFIX}device-pointer-unsupported"

    def __init__(self, reason, *, target=None, node=None):
        self.source_location = getattr(node, "source_location", None)
        self.missing_capabilities = ("device-pointer",)
        super().__init__(f"{reason} has no translation", target=target, code=self.code)


def write_pointers_as_references(program, target, source) -> None:
    """Write the pointers of a ``program`` read from Slang as buffer references."""
    if str(source or "").lower() != "slang" or not isinstance(program, A.ShaderNode):
        return
    if not any(isinstance(node, A.PointerType) for node in program.walk()):
        return
    resolve_type_aliases(program, target, keep=False)
    if _LocalAddresses(program).found:
        return
    pointees = {}
    _name_types(program, pointees, set())
    for name, pointee in pointees.items():
        declare_block(program, reference_block(name, pointee))
    layouts = _Layouts(program, pointees)
    for struct in program.structs:
        if struct.name in pointees:
            alignment = layouts.of(pointees[struct.name], "scalar").alignment
            struct.attributes[0].arguments = [_number(alignment)]
    _Pointers(program, target, pointees, layouts).run_program()


class _LocalAddresses(ScopedWalker):
    """Looks for ``&place`` of a variable or a buffer element, which has no 64-bit address in SPIR-V.

    Slang programs for the CPU and CUDA have them. :mod:`.memory_pointers` writes those pointers as indices.
    """

    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.found = False
        self.run_program()

    def visit(self, node):
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            self.found = self.found or not self.is_device_memory(node.operand)

    def declare(self, node):
        name = getattr(node.var_type, "name", None)
        if name == "auto" or node.var_type is None:
            pointer = self.scope.node_type(node.initial_value)
            if isinstance(pointer, A.PointerType):
                self.scope.declare(node.name, pointer)
                return
        super().declare(node)

    def is_device_memory(self, place):
        while isinstance(place, (A.MemberAccessNode, A.ArrayAccessNode)):
            element = isinstance(place, A.ArrayAccessNode)
            place = place.array_expr if element else place.object_expr
            if isinstance(self.scope.node_type(place), A.PointerType):
                return True
        return not isinstance(place, A.IdentifierNode)


def _name_types(root, pointees, seen):
    """Replace every pointer type below ``root`` by the name of its block, the innermost first."""
    if id(root) in seen:
        return
    seen.add(id(root))
    for slot, child in _nodes(root):
        _name_types(child, pointees, seen)
        if isinstance(child, A.PointerType):
            _put(slot, _pointer_type(child, pointees))


def _pointer_type(pointer, pointees):
    text = re.sub(r"\W+", "_", _type_text(pointer.pointee_type)).strip("_")
    name = _PREFIX + text
    pointees.setdefault(name, pointer.pointee_type)
    return A.NamedType(name)


def _type_text(node):
    if isinstance(node, A.ArrayType):
        size = getattr(node.size, "value", None) or getattr(node.size, "name", "")
        return f"{_type_text(node.element_type)}_{size}"
    if isinstance(node, A.VectorType):
        return f"{_type_text(node.element_type)}{node.size}"
    if isinstance(node, A.MatrixType):
        return f"{_type_text(node.element_type)}{node.rows}x{node.cols}"
    arguments = getattr(node, "generic_args", None) or []
    return "_".join([str(node.name), *map(_type_text, arguments)])


def _nodes(node):
    """``(slot, child)`` of every node ``node`` holds, the types included; ``slot`` is for :func:`_put`."""
    for field, value in list(vars(node).items()):
        if field in ("parent", "source_location"):
            continue
        if isinstance(value, A.ASTNode):
            yield (vars(node), field), value
        elif isinstance(value, (list, dict)):
            pairs = enumerate(value) if isinstance(value, list) else value.items()
            for key, item in list(pairs):
                if isinstance(item, A.ASTNode):
                    yield (value, key), item


def _put(slot, node):
    holder, key = slot
    holder[key] = node


def reference_block(name, pointee, alignment=1, rules="scalar"):
    """The block of a buffer reference that holds one ``pointee``, laid out by ``rules``."""
    return A.StructNode(
        name,
        [A.StructMemberNode("value", pointee)],
        attributes=[
            A.AttributeNode("buffer_reference", [_number(alignment)]),
            A.AttributeNode("buffer_layout", [A.IdentifierNode(rules)]),
        ],
    )


def declare_block(program, block):
    """Declare ``block`` after the structure it holds, since a structure may name a block declared later."""
    names = [struct.name for struct in program.structs]
    pointee = getattr(block.members[0].member_type, "name", None)
    after = names.index(pointee) + 1 if pointee in names else 0
    program.structs.insert(after, block)


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _address(node):
    return call("uint64_t", [node])


def _is_null(node):
    return isinstance(node, A.IdentifierNode) and node.name == "nullptr"


class _Pointers(ScopedWalker):
    infers_locals = True
    # How the memory behind the pointers is laid out.
    rules = "scalar"

    def __init__(self, program, target, pointees, layouts):
        super().__init__(program)
        self.target = target
        self.pointees = pointees
        self.layouts = layouts
        self.parameters = {}
        for node in program.walk():
            if isinstance(node, A.FunctionNode):
                types = [parameter.param_type for parameter in node.parameters]
                self.parameters.setdefault(node.name, []).append(types)
        self.returned = None

    def refuse(self, reason, node=None):
        raise DevicePointerError(reason, target=self.target, node=node)

    def pointer(self, node):
        """The block of the pointer ``node`` is, or ``None`` when it is no pointer."""
        if isinstance(node, A.FunctionCallNode):
            name = getattr(node.function, "name", None)
            if name in self.pointees:
                return name
            name = getattr(self.scope.functions.get(name), "name", None)
        elif isinstance(node, A.BinaryOpNode):
            if node.operator not in ("+", "-"):
                return None
            return self.pointer(node.left) or self.pointer(node.right)
        elif isinstance(node, A.TernaryOpNode):
            return self.pointer(node.true_expr) or self.pointer(node.false_expr)
        elif isinstance(node, A.AssignmentNode):
            return self.pointer(node.target)
        else:
            held = self.scope.node_type(node)
            if held is None and isinstance(
                node, (A.MemberAccessNode, A.ArrayAccessNode)
            ):
                # ``nodes[i].next``: the scope knows no type for the moved pointer ``nodes + i``.
                held = self.place_type(node)
            name = getattr(held, "name", None)
        return name if name in self.pointees else None

    # Statements -------------------------------------------------------------------------------------------

    def run(self, function, stage):
        self.returned = getattr(function.return_type, "name", None)
        super().run(function, stage)

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode, A.TypeNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ExpressionStatementNode):
                set_child(child, "expression", None, self.statement(child.expression))
            elif isinstance(
                child, (A.StatementNode, A.VariableNode)
            ) and not isinstance(child, A.AssignmentNode):
                self._walk(child)
            elif field == "condition":
                set_child(node, field, key, self.condition(self.value(child)))
            elif isinstance(node, A.ForNode):
                set_child(node, field, key, self.statement(child))
            elif isinstance(child, (A.ExpressionNode, A.AssignmentNode)):
                set_child(node, field, key, self.value(child))
        if isinstance(node, A.VariableNode):
            self.declare_local(node)
        elif isinstance(node, A.ReturnNode) and node.value is not None:
            set_child(node, "value", None, self.convert(node.value, self.returned))
        if scoped:
            self.scope.pop()

    def declare_local(self, node):
        declared = getattr(node.var_type, "name", None)
        if node.var_type is None or declared == "auto":
            name = self.pointer(node.initial_value) if node.initial_value else None
            if name is not None:
                node.var_type = A.NamedType(name)
        elif node.initial_value is not None:
            set_child(
                node, "initial_value", None, self.convert(node.initial_value, declared)
            )
        self.declare(node)

    def statement(self, node):
        """Rewrite an expression whose value is not used."""
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            set_child(node, "operand", None, self.value(node.operand))
            if self.pointer(node.operand):
                return self.stepped(node.operand, node.operator[0], node)
            return node
        return self.value(node)

    def stepped(self, target, sign, node):
        if not is_pure(target):
            self.refuse("a step of a pointer whose place has side effects", node)
        moved = A.BinaryOpNode(clone(target), sign, _number(1))
        return A.AssignmentNode(target, moved)

    # Expressions ------------------------------------------------------------------------------------------

    def convert(self, node, name):
        """``node`` as a value of the type ``name``: ``nullptr`` becomes the address 0 of a pointer type."""
        if name not in self.pointees:
            return node
        if _is_null(node):
            return call(name, [_address(_number(0))])
        if isinstance(node, A.TernaryOpNode):
            for field in ("true_expr", "false_expr"):
                set_child(node, field, None, self.convert(getattr(node, field), name))
        return node

    def condition(self, node):
        if _is_null(node):
            return A.LiteralNode(False, A.PrimitiveType("bool"))
        if self.pointer(node) is None:
            return node
        return A.BinaryOpNode(_address(node), "!=", _address(_number(0)))

    def value(self, node):
        """Rewrite an expression, its operands first."""
        if not isinstance(node, A.ASTNode) or isinstance(node, A.TypeNode):
            return node
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            return self.address(self.value(node.operand), node)
        for field, key in child_slot_list(node):
            set_child(node, field, key, self.value(get_child(node, field, key)))
        rewrite = {
            A.MemberAccessNode: self.member,
            A.PointerAccessNode: self.member,
            A.ArrayAccessNode: self.element,
            A.UnaryOpNode: self.unary,
            A.BinaryOpNode: self.binary,
            A.TernaryOpNode: self.selection,
            A.AssignmentNode: self.assignment,
            A.PointerReinterpretNode: self.cast,
            A.CastNode: self.cast,
            A.FunctionCallNode: self.call,
        }.get(type(node))
        return node if rewrite is None else rewrite(node)

    def member(self, node):
        base = getattr(node, "object_expr", None) or node.pointer_expr
        if self.pointer(base) is None:
            return node
        return A.MemberAccessNode(self.pointee(base), node.member)

    @staticmethod
    def pointee(pointer):
        return A.MemberAccessNode(pointer, "value")

    def element(self, node):
        base = node.array_expr
        if self.pointer(base) is None:
            return node
        index = node.index_expr
        if isinstance(index, A.LiteralNode) and not index.value:
            return self.pointee(base)
        return self.pointee(A.BinaryOpNode(base, "+", index))

    def unary(self, node):
        name = self.pointer(node.operand)
        if name is None:
            return node
        if node.operator == "*":
            return self.pointee(node.operand)
        if node.operator == "!":
            return A.BinaryOpNode(_address(node.operand), "==", _address(_number(0)))
        if node.operator in ("++", "--"):
            sign = node.operator[0]
            assignment = self.stepped(node.operand, sign, node)
            if not node.is_postfix:
                return assignment
            back = "-" if sign == "+" else "+"
            return A.BinaryOpNode(assignment, back, _number(1))
        return node

    def binary(self, node):
        if node.operator in ("&&", "||"):
            set_child(node, "left", None, self.condition(node.left))
            set_child(node, "right", None, self.condition(node.right))
            return node
        left, right = self.pointer(node.left), self.pointer(node.right)
        if left is None and right is None:
            return node
        if node.operator in _COMPARISONS:
            set_child(node, "left", None, _address(self.convert(node.left, right)))
            set_child(node, "right", None, _address(self.convert(node.right, left)))
        elif left is not None and right is not None:
            self.refuse("the difference of two device pointers", node)
        elif right is not None and node.operator == "+":
            return A.BinaryOpNode(node.right, "+", node.left)
        return node

    def selection(self, node):
        set_child(node, "condition", None, self.condition(node.condition))
        return self.convert(node, self.pointer(node))

    def assignment(self, node):
        name = self.pointer(node.target)
        if name is None:
            return node
        if node.operator == "=":
            set_child(node, "value", None, self.convert(node.value, name))
            return node
        if not is_pure(node.target):
            self.refuse("a step of a pointer whose place has side effects", node)
        moved = A.BinaryOpNode(clone(node.target), node.operator[:-1], node.value)
        return A.AssignmentNode(node.target, moved)

    def cast(self, node):
        name = getattr(node.target_type, "name", None)
        if name not in self.pointees:
            return node
        return self.made(name, node.expression)

    def made(self, name, value):
        if _is_null(value):
            return self.convert(value, name)
        if self.pointer(value) == name:
            return value
        return call(name, [_address(value)])

    def call(self, node):
        name = getattr(node.function, "name", None)
        arguments = node.arguments
        if name in self.pointees and len(arguments) == 1:
            return self.made(name, arguments[0])
        if name == "bool" and len(arguments) == 1 and self.pointer(arguments[0]):
            return self.condition(arguments[0])
        for types in self.parameters.get(name, ()):
            if len(types) >= len(arguments):
                for index, argument in enumerate(arguments):
                    declared = getattr(types[index], "name", None)
                    arguments[index] = self.convert(argument, declared)
        return node

    # Addresses --------------------------------------------------------------------------------------------

    def address(self, place, node):
        """The pointer ``&place``."""
        base, offset, layout = self.location(place, node)
        if isinstance(place, A.MemberAccessNode) and base is place.object_expr:
            return base
        pointee = self.place_type(place) or A.NamedType(layout.text)
        name = _pointer_type(A.PointerType(pointee), self.pointees).name
        if name not in self.scope.structs:
            block = reference_block(name, pointee, rules=self.rules)
            block.attributes[0].arguments = [_number(layout.alignment)]
            declare_block(self.program, block)
            self.scope.structs[name] = {"value": pointee}
        return call(name, [A.BinaryOpNode(_address(base), "+", _address(offset))])

    def place_type(self, place):
        """The declared type of memory reached through a pointer, or ``None`` for a component of a vector."""
        if isinstance(place, A.MemberAccessNode):
            name = self.pointer(place.object_expr)
            if name is not None:
                return self.pointees[name]
            owner = getattr(self.place_type(place.object_expr), "name", None)
            return self.scope.structs.get(owner, {}).get(place.member)
        if isinstance(place, A.ArrayAccessNode):
            held = self.place_type(place.array_expr)
            return held.element_type if isinstance(held, A.ArrayType) else None
        return None

    def location(self, place, node):
        """``(pointer, offset, layout)`` of memory reached through a pointer."""
        if isinstance(place, A.MemberAccessNode):
            name = self.pointer(place.object_expr)
            if name is not None and place.member == "value":
                layout = self.layouts.of(self.pointees[name], self.rules)
                return place.object_expr, _number(0), layout
            base, offset, layout = self.location(place.object_expr, node)
            if layout.form == "struct":
                for member, inner, start in layout.members:
                    if member == place.member:
                        return base, _plus(offset, _number(start)), inner
            if layout.form == "value" and place.member in _LANES:
                start = _LANES[place.member] * layout.stride
                return base, _plus(offset, _number(start)), layout.element
        elif isinstance(place, A.ArrayAccessNode):
            base, offset, layout = self.location(place.array_expr, node)
            if layout.element is not None and not layout.row_major:
                step = A.BinaryOpNode(place.index_expr, "*", _number(layout.stride))
                if isinstance(place.index_expr, A.LiteralNode):
                    step = _number(int(place.index_expr.value) * layout.stride)
                return base, _plus(offset, step), layout.element
        return self.refuse("the address of a value outside device memory", node)


def _plus(left, right):
    if isinstance(left, A.LiteralNode) and isinstance(right, A.LiteralNode):
        return _number(left.value + right.value)
    if isinstance(left, A.LiteralNode) and not left.value:
        return right
    return A.BinaryOpNode(left, "+", right)
