"""Local pointers into one buffer of an array of buffers, as that buffer and an index.

A Metal argument buffer holds arrays of device pointers, which the languages without pointers have as arrays of
buffers. A kernel takes one of them and counts on from it:

.. code-block:: c

    device float* p = args.params[tensor] + start;     const uint p_buffer = tensor;
    p += step;                                          int p_at = start;
    put(p + i);                                         p_at += step;
    total += *p;                                        put(args.params[p_buffer] + (p_at + i));
                                                        total += args.params[p_buffer][p_at];

:func:`index_buffer_array_pointers` writes such a pointer out wherever it stands, since the generators follow
``args.params[t] + k`` into a function, a reference or an index, and not every one a name that was given that value.
A pointer that is assigned another buffer or compared stays as it is.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .. import ast as A
from .hub_types import iter_functions
from .non_uniform_indices import without_non_uniform_qualifier
from .rewrite import child_slots, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = [
    "PointerRewrite",
    "index_buffer_array_pointers",
    "is_buffer_of_array",
    "is_buffer_type",
    "keeps_its_buffers",
    "kind_name",
    "pointer_terms",
    "root_of",
    "set_subscript",
    "subscripts_of",
    "sum_of",
]

_NATIVE_POINTERS = frozenset({"metal", "cuda", "hip", "opencl"})
_STEPS = frozenset({"+=", "-="})
_COUNTS = frozenset({"++", "--"})
_WRITES = _COUNTS | {"&"}
_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">=", "&&", "||"})
_NAMES = {("i", 64): "int64_t", ("u", 64): "uint64_t", ("u", 32): "uint"}


def index_buffer_array_pointers(program, target, passed=False) -> None:
    """Write local pointers into the buffers of an array as indices into them, for a target without pointers.

    With ``passed`` also those that only stand for a whole buffer, where a function gets them.
    """
    target = str(target or "").lower()
    if target in _NATIVE_POINTERS or not isinstance(program, A.ShaderNode):
        return
    walker = _BufferPointers(program, target != "directx")
    walker.run_program()
    for function in iter_functions(program):
        found = walker.found.get(id(function))
        if found:
            PointerRewrite(function, walker.subscripts).run(found, passed)


def is_buffer_type(declared):
    """Whether ``declared`` is one of HLSL's structured buffer types."""
    return str(getattr(declared, "name", "")).endswith("StructuredBuffer")


def is_buffer_of_array(scope, buffer, names_buffers=True):
    """Whether ``buffer`` is an element of an array of pointers, or of structured buffers with ``names_buffers``."""
    if not isinstance(buffer, A.ArrayAccessNode):
        return False
    array = scope.node_type(buffer.array_expr)
    element = getattr(array, "element_type", None)
    if not isinstance(array, A.ArrayType):
        return False
    return isinstance(element, A.PointerType) or (
        names_buffers and is_buffer_type(element)
    )


def root_of(buffer):
    """The variable that ``args.grads[t]`` starts from, or ``None``."""
    while isinstance(buffer, (A.ArrayAccessNode, A.MemberAccessNode)):
        indexed = isinstance(buffer, A.ArrayAccessNode)
        buffer = buffer.array_expr if indexed else buffer.object_expr
    return buffer if isinstance(buffer, A.IdentifierNode) else None


def keeps_its_buffers(function, buffer) -> bool:
    """Whether the array of ``buffer`` comes from the host: not a variable of ``function``, nor written by it."""
    root, depth = root_of(buffer), len(subscripts_of(buffer))
    if root is None:
        return False
    for node in function.body.walk():
        if isinstance(node, A.VariableNode) and node.name == root.name:
            return False
        written = node.target if isinstance(node, A.AssignmentNode) else None
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            written = node.operand
        if (
            isinstance(written, A.ArrayAccessNode)
            and len(subscripts_of(written)) == depth
            and getattr(root_of(written), "name", None) == root.name
        ):
            return False
    return True


def pointer_terms(value, scope=None):
    """``(p, [a, b])`` of the pointer expression ``p + a + b``, which ``(p + a) + b`` and ``&p[a]`` are too.

    The last term of ``p + a - b`` is ``-b``, a signed number where ``scope`` knows the type of ``b``.
    """
    offsets, taken = [], []
    while True:
        if isinstance(value, A.BinaryOpNode) and value.operator == "+":
            offsets.insert(0, value.right)
            value = value.left
        elif isinstance(value, A.BinaryOpNode) and value.operator == "-":
            taken.insert(0, _signed(value.right, scope))
            value = value.left
        elif (
            isinstance(value, A.UnaryOpNode)
            and value.operator == "&"
            and isinstance(value.operand, A.ArrayAccessNode)
        ):
            offsets.insert(0, value.operand.index_expr)
            value = value.operand.array_expr
        else:
            return value, offsets + [A.UnaryOpNode("-", number) for number in taken]


def _signed(number, scope):
    """``number`` as a signed one, since minus a ``uint`` is a large number to a sum of 64 bits."""
    kind = scope.infer(number) if scope else None
    if kind is None or kind.kind != "u":
        return number
    name = "int64_t" if kind.bits == 64 else "int"
    return A.FunctionCallNode(A.IdentifierNode(name), [number])


def sum_of(terms):
    total = terms[0]
    for term in terms[1:]:
        if isinstance(term, A.UnaryOpNode) and term.operator == "-":
            total = A.BinaryOpNode(total, "-", term.operand)
        else:
            total = A.BinaryOpNode(total, "+", term)
    return total


def subscripts_of(buffer):
    """The nodes of ``args[i].params[t]`` that index an array."""
    found = []
    while isinstance(buffer, (A.ArrayAccessNode, A.MemberAccessNode)):
        if isinstance(buffer, A.ArrayAccessNode):
            found.insert(0, buffer)
            buffer = buffer.array_expr
        else:
            buffer = buffer.object_expr
    return found


def set_subscript(node, name) -> None:
    """Index the array of ``node`` with the variable ``name``, still marked where its index may differ."""
    marked = node.index_expr
    if without_non_uniform_qualifier(marked) is marked:
        set_child(node, "index_expr", None, A.IdentifierNode(name))
    else:
        set_child(marked, "arguments", 0, A.IdentifierNode(name))


def kind_name(kinds):
    """The integer type of a sum of values of ``kinds``."""
    bits = max([kind.bits for kind in kinds] + [32])
    signed = "u" if any(k.kind == "u" and k.bits == bits for k in kinds) else "i"
    return _NAMES.get((signed, bits), "int")


class _BufferPointers(ScopedWalker):
    """The local pointers of each function that start in a buffer of an array, with the type of their offset."""

    def __init__(self, program, names_buffers):
        super().__init__(program)
        self.names_buffers = names_buffers
        self.found, self.subscripts, self.function = {}, {}, None

    def run(self, function, stage):
        self.function = function
        super().run(function, stage)

    def visit_declaration(self, node):
        if not isinstance(node.var_type, A.PointerType) or node.initial_value is None:
            return
        buffer, offsets = pointer_terms(node.initial_value, self.scope)
        if not is_buffer_of_array(self.scope, buffer, self.names_buffers):
            return
        if not keeps_its_buffers(self.function, buffer):
            return
        kinds = [self.scope.infer(offset) for offset in offsets]
        subscripts = {
            id(node): self.scope.infer(without_non_uniform_qualifier(node.index_expr))
            for node in subscripts_of(buffer)
        }
        if None in kinds or None in subscripts.values():
            return
        self.found.setdefault(id(self.function), []).append(
            (node, buffer, offsets, kind_name(kinds))
        )
        for node_id, kind in subscripts.items():
            self.subscripts[node_id] = kind_name([kind])


class _Place(NamedTuple):
    """A pointer ``buffer + index``, whose index is ``None`` for the buffer itself."""

    buffer: Any
    index: Any

    def node(self):
        buffer = clone(self.buffer)
        return A.BinaryOpNode(buffer, "+", self.index) if self.index else buffer

    def moved(self, operator, by):
        if self.index is not None:
            by = A.BinaryOpNode(self.index, operator, by)
        elif operator == "-":
            by = A.UnaryOpNode("-", by)
        return _Place(self.buffer, by)

    def element(self, by=None):
        if by is None:
            by = self.index or A.LiteralNode(0, A.PrimitiveType("int"))
        else:
            by = self.moved("+", by).index
        return A.ArrayAccessNode(clone(self.buffer), by)


class PointerRewrite:
    """The pointers of one function written out."""

    def __init__(self, function, subscript_types):
        self.function, self.subscript_types = function, subscript_types
        nodes = list(function.walk())
        self.locals = [n for n in nodes if isinstance(n, A.VariableNode)]
        self.names = [n.name for n in self.locals]
        self.names += [p.name for p in function.parameters or []]
        self.names += [n.name for n in nodes if isinstance(n, A.IdentifierNode)]
        self.places = {}

    def run(self, found, passed=False, always=False):
        """Write the pointers of ``found`` out, and return whether each of them could be.

        A pointer that only stands for a whole buffer stays, but with ``passed`` where a function gets it.
        """
        moved = {}
        for declaration, buffer, offsets, kind in found:
            uses = self.uses(declaration.name)
            if uses is not None and (
                always or uses or offsets or passed and self.passes(declaration.name)
            ):
                moved[id(declaration)] = declaration, buffer, offsets, kind, uses
        blocks = [
            (node, index, statement)
            for node in self.function.walk()
            if isinstance(node, A.BlockNode)
            for index, statement in enumerate(node.statements)
            if id(statement) in moved
        ]
        if not blocks:
            return False
        written = {}
        for _, _, statement in blocks:
            written[id(statement)] = self.declarations(*moved[id(statement)])
        for block in {id(node): node for node, _, _ in blocks}.values():
            block.statements = [
                new for old in block.statements for new in written.get(id(old), (old,))
            ]
        self.written(self.function.body)
        return len(written) == len(found)

    def passes(self, name):
        """Whether a function gets the pointer ``name``."""
        return any(
            isinstance(pointer_terms(argument)[0], A.IdentifierNode)
            and pointer_terms(argument)[0].name == name
            for node in self.function.body.walk()
            if isinstance(node, A.FunctionCallNode)
            for argument in node.arguments or []
        )

    def uses(self, name):
        """Whether ``name`` is counted on (True) or only read (False), or None where it is no buffer and index."""
        if [n.name for n in self.locals].count(name) != 1 or name in {
            p.name for p in self.function.parameters or []
        }:
            return None
        pointers = {
            n.name for n in self.locals if isinstance(n.var_type, A.PointerType)
        } | {
            p.name
            for p in self.function.parameters or []
            if isinstance(p.param_type, A.PointerType)
        }
        counted = False
        for parent in self.function.body.walk():
            for field, key in child_slots(parent):
                child = get_child(parent, field, key)
                if not isinstance(child, A.IdentifierNode) or child.name != name:
                    continue
                if isinstance(parent, A.AssignmentNode) and child is parent.target:
                    if parent.operator not in _STEPS:
                        return None
                    counted = True
                elif isinstance(parent, A.UnaryOpNode):
                    if parent.operator in _COUNTS:
                        counted = True
                    elif parent.operator != "*":
                        return None
                elif isinstance(parent, A.BinaryOpNode):
                    other = parent.right if child is parent.left else parent.left
                    if parent.operator in _COMPARISONS or any(
                        isinstance(node, A.IdentifierNode) and node.name in pointers
                        for node in other.walk()
                    ):
                        return None
                elif isinstance(parent, (A.IfNode, A.WhileNode, A.TernaryOpNode)):
                    # A null test, or one of several buffers.
                    return None
        return counted

    def fresh(self, stem):
        name, count = stem, 1
        while name in self.names:
            count += 1
            name = f"{stem}_{count}"
        self.names.append(name)
        return name

    def constant(self, node):
        if isinstance(node, A.LiteralNode):
            return True
        if not isinstance(node, A.IdentifierNode):
            return False
        declared = [local for local in self.locals if local.name == node.name]
        if declared:
            return all("const" in local.qualifiers for local in declared)
        parameters = [p for p in self.function.parameters or [] if p.name == node.name]
        return bool(parameters) and node.name not in self.changed()

    def changed(self):
        """The names that the function may write: assigned, counted, or passed on by themselves."""
        found = set()
        for node in self.function.body.walk():
            if isinstance(node, A.AssignmentNode):
                found |= _names(node.target)
            elif isinstance(node, A.UnaryOpNode) and node.operator in _WRITES:
                found |= _names(node.operand)
            elif (
                isinstance(node, A.FunctionCallNode)
                and without_non_uniform_qualifier(node) is node
            ):
                for argument in node.arguments or []:
                    if isinstance(argument, A.IdentifierNode):
                        found.add(argument.name)
        return found

    def declarations(self, declaration, buffer, offsets, kind, counted):
        """The numbers that stand for the pointer of ``declaration``."""
        declared, written = [], clone(buffer)
        for original, node in zip(subscripts_of(buffer), subscripts_of(written)):
            number = without_non_uniform_qualifier(node.index_expr)
            if self.constant(number):
                continue
            name = self.fresh(f"{declaration.name}_buffer")
            declared.append(_local(name, self.subscript_types[id(original)], number))
            set_subscript(node, name)
        if not counted and (
            not offsets or len(offsets) == 1 and self.constant(offsets[0])
        ):
            index = offsets[0] if offsets else None
            self.places[declaration.name] = _Place(written, index)
            return declared
        name = self.fresh(f"{declaration.name}_at")
        start = sum_of(offsets) if offsets else A.LiteralNode(0, A.PrimitiveType("int"))
        declared.append(_local(name, kind, start, constant=not counted))
        self.places[declaration.name] = _Place(written, A.IdentifierNode(name))
        return declared

    def written(self, node):
        """``node`` without the pointers, or the place that it points to."""
        if isinstance(node, A.IdentifierNode) and node.name in self.places:
            place = self.places[node.name]
            return _Place(place.buffer, place.index and clone(place.index))
        places = {}
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode) or isinstance(child, A.FunctionNode):
                continue
            new = self.written(child)
            if isinstance(new, _Place):
                places[field, key] = new
            elif new is not child:
                set_child(node, field, key, new)
        return self.combined(node, places) if places else node

    def combined(self, node, places):
        """``node`` whose operands ``places`` are pointers."""
        first = next(iter(places.values()))
        if isinstance(node, A.UnaryOpNode):
            if node.operator == "*":
                return first.element()
            return _Place(
                first.buffer,
                A.UnaryOpNode(node.operator, first.index, node.is_postfix),
            )
        if isinstance(node, A.ArrayAccessNode) and ("array_expr", None) in places:
            return first.element(node.index_expr)
        if isinstance(node, A.PointerAccessNode):
            return A.MemberAccessNode(first.element(), node.member)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            if ("left", None) in places:
                return first.moved(node.operator, node.right)
            index = first.index
            index = A.BinaryOpNode(node.left, "+", index) if index else node.left
            return _Place(first.buffer, index)
        if isinstance(node, A.AssignmentNode) and ("target", None) in places:
            set_child(node, "target", None, places.pop(("target", None)).index)
        unread = isinstance(node, A.ExpressionStatementNode)
        for (field, key), place in places.items():
            counts = unread or isinstance(node, A.ForNode) and field == "update"
            set_child(node, field, key, place.index if counts else place.node())
        return node


def _names(node):
    return {n.name for n in node.walk() if isinstance(n, A.IdentifierNode)}


def _local(name, kind, value, constant=True):
    return A.VariableNode(
        name,
        A.PrimitiveType(kind),
        value,
        qualifiers=["const"] if constant else [],
        is_mutable=not constant,
    )
