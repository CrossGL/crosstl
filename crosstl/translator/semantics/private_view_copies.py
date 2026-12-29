"""Local arrays that a function reads as another type through a pointer it is given.

ggml's CUDA kernels read the scales of a block as bytes, and pass that view on::

    uint16_t aux[2];
    aux[0] = scales[j] & 0x3f3f;  aux[1] = scales[j + 2] & 0x3f3f;
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
    return dot(v, u, sc, m);

:mod:`.private_views` writes each access to such a view on the array itself, which needs the array in reach.
:func:`copy_private_views` gives the view an array of its own type where a function receives the pointer, or where it
moves::

    uint8_t aux_view[4];
    aux_view[0] = ((const uint8_t*) aux)[0];  ...  // written by private_views
    const uint8_t* sc = aux_view;

That holds as long as nothing writes through the view, and nothing changes the array while the view is in scope. The
program stays as it is otherwise, and for views of more than 64 elements.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .memory_places import pointee_type
from .memory_views import _ViewError, layout_rules, packs_vectors
from .private_views import (
    _NATIVE_POINTERS,
    _has_casts,
    _int,
    _Layouts,
    _nodes,
    _only_dereferenced,
    _private_cast_names,
)
from .rewrite import child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["copy_private_views"]

_MOST = 64
_MOVES = ("+=", "-=")
# The statements in front of which the array of a view can be declared.
_STATEMENTS = (
    A.VariableNode,
    A.AssignmentNode,
    A.ExpressionStatementNode,
    A.ReturnNode,
    A.FunctionCallNode,
)


class _Copies(ScopedWalker):
    def __init__(self, program, layouts):
        super().__init__(program)
        self.layouts = layouts
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.readers = {}

    def run(self, function, stage):
        if function.body is None or not _has_casts(function):
            return
        self.function = function
        self.locals = _private_cast_names(function)
        self.taken = {
            node.name
            for node in _nodes(function.body)
            if isinstance(getattr(node, "name", None), str)
        }
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.BlockNode):
            return
        statements = []
        for index, statement in enumerate(node.statements):
            if isinstance(statement, _STATEMENTS):
                statements += self.copies(statement, node.statements[index:])
            statements.append(statement)
        node.statements = statements

    def copies(self, statement, rest):
        """The arrays for the views that ``statement`` passes on, which reads them from then on.

        ``rest`` is the statement and what follows it in its block.
        """
        made = []
        declares = _declares_pointer(statement)
        for parent, field, key, cast in _views(statement):
            count = self.count(cast)
            if count is None:
                continue
            if declares and _only_dereferenced(self.function, statement.name):
                continue
            array = cast.expression.name
            if not self.only_read(rest if declares else [statement], array, ()):
                continue
            name = self.unused(f"{array}_view")
            kind = A.ArrayType(clone(cast.target_type.pointee_type), _int(count))
            made.append(A.VariableNode(name, kind))
            for index in range(count):
                made.append(
                    A.AssignmentNode(
                        A.ArrayAccessNode(A.IdentifierNode(name), _int(index)),
                        A.ArrayAccessNode(clone(cast), _int(index)),
                    )
                )
            set_child(parent, field, key, A.IdentifierNode(name))
        return made

    def unused(self, name):
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    def count(self, cast):
        """How many elements the view ``cast`` of a private array has, or ``None``."""
        name = cast.expression.name
        declared = self.scope.lookup(name) if name in self.locals else None
        if not isinstance(declared, A.ArrayType):
            return None
        layouts = self.layouts
        try:
            whole = layouts.size(layouts.shape(declared))
            element = layouts.stride(layouts.shape(cast.target_type.pointee_type))
        except _ViewError:
            return None
        count = whole // element if whole % element == 0 else 0
        return count if 0 < count <= _MOST else None

    # Writes ---------------------------------------------------------------------------------------------------------

    def only_read(self, roots, name, calls):
        """Whether nothing in ``roots`` writes the memory of the array or the pointer ``name``."""
        return all(self.reads(root, name, calls) for root in roots)

    def reads(self, node, name, calls):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not self.reads(child, name, calls):
                return False
            if _leads_to(child, name) and not self.is_read(
                node, field, key, child, name, calls
            ):
                return False
        return True

    def is_read(self, node, field, key, child, name, calls):
        """Whether ``node`` only reads through its ``child``, a pointer into ``name`` or a place there."""
        pointer = _is_pointer(child, name)
        if isinstance(node, A.AssignmentNode):
            if field == "target":
                # A pointer may move.
                return isinstance(child, A.IdentifierNode) and node.operator in _MOVES
            return not pointer
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            return isinstance(child, A.IdentifierNode)
        if isinstance(node, A.VariableNode):
            return not pointer or self.only_read(self.behind(node), node.name, calls)
        if isinstance(node, A.FunctionCallNode):
            return not pointer or (
                field == "arguments" and self.parameter_is_read(node, key, calls)
            )
        return not pointer or not isinstance(node, (A.ReturnNode, A.MemberAccessNode))

    def behind(self, declaration):
        """The statements that follow ``declaration`` in its block, or the whole function."""
        for node in _nodes(self.function.body):
            if isinstance(node, A.BlockNode):
                for index, statement in enumerate(node.statements):
                    if statement is declaration:
                        return node.statements[index + 1 :]
        return [self.function.body]

    def parameter_is_read(self, node, position, calls):
        """Whether the functions that ``node`` may call only read what their parameter at ``position`` points to."""
        name = call_name(node)
        found = self.functions.get(name)
        if not found or name in calls:
            return False
        return all(self.is_reader(f, position, (*calls, name)) for f in found)

    def is_reader(self, function, position, calls):
        key = id(function), position
        if key not in self.readers:
            parameters = function.parameters or []
            if function.body is None or len(parameters) <= position:
                return False
            outer, self.function = self.function, function
            self.readers[key] = self.only_read(
                [function.body], parameters[position].name, calls
            )
            self.function = outer
        return self.readers[key]


def _declares_pointer(statement):
    return (
        isinstance(statement, A.VariableNode)
        and pointee_type(statement, "var_type") is not None
    )


def _views(statement):
    """``(parent, field, key, cast)`` of the casts of a variable that ``statement`` gives a function or a pointer."""
    pending = [statement]
    while pending:
        node = pending.pop()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            pending.append(child)
            if not isinstance(node, A.FunctionCallNode) and not (
                node is statement and _declares_pointer(node)
            ):
                continue
            parent = node
            while isinstance(child, A.BinaryOpNode) and child.operator in ("+", "-"):
                parent, field, key, child = child, "left", None, child.left
            if isinstance(child, A.PointerReinterpretNode) and isinstance(
                child.expression, A.IdentifierNode
            ):
                yield parent, field, key, child


def _is_pointer(node, name):
    """Whether the value of ``node`` is a pointer into the memory of ``name``."""
    if isinstance(node, A.IdentifierNode):
        return node.name == name
    if isinstance(node, A.PointerReinterpretNode):
        return _is_pointer(node.expression, name)
    if isinstance(node, A.BinaryOpNode):
        return node.operator in ("+", "-") and (
            _is_pointer(node.left, name) or _is_pointer(node.right, name)
        )
    if isinstance(node, A.TernaryOpNode):
        return _is_pointer(node.true_expr, name) or _is_pointer(node.false_expr, name)
    if isinstance(node, A.UnaryOpNode):
        if node.operator == "&":
            return _leads_to(node.operand, name)
        return node.operator in ("++", "--") and _is_pointer(node.operand, name)
    return False


def _leads_to(node, name):
    """Whether ``node`` is a pointer into the memory of ``name`` or names a place there."""
    while True:
        if isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        elif isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.PointerAccessNode):
            node = node.pointer_expr
        elif isinstance(node, A.UnaryOpNode) and node.operator == "*":
            node = node.operand
        else:
            return _is_pointer(node, name)


def copy_private_views(program, target, source="") -> None:
    """Give each view of a local array that ``program`` passes to a function an array of its own type."""
    target = str(target or "").lower()
    if target in _NATIVE_POINTERS or target == str(source or "").lower() == "metal":
        return
    if not any(_has_casts(f) for f in iter_functions(program)):
        return
    layouts = _Layouts(program, layout_rules(source), packs_vectors(source), False)
    _Copies(program, layouts).run_program()
