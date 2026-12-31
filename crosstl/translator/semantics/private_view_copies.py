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

A function that writes one value of another type through a reference, ``g(*(uint*) &f)``, gets a variable of that type,
which is stored in ``f`` when the function returns::

    uint f_view = *(uint*) &f;
    g(f_view);
    *(uint*) &f = f_view;
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .local_references import _writable_positions
from .memory_places import pointee_type
from .memory_pointers import WORD_VIEWS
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
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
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
    def __init__(self, program, layouts, target):
        super().__init__(program)
        # HLSL and GLSL have a form of their own for a view of a structure, unless the program is asked for words.
        self.structures = target not in ("directx", "opengl") or bool(
            program.annotations.get(WORD_VIEWS)
        )
        self.layouts = layouts
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.readers = {}
        self.aliases = {}
        self.writable = _writable_positions(iter_functions(program))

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
            stores = []
            if isinstance(statement, _STATEMENTS):
                loads, stores = self.copies(statement, node.statements[index:])
                values, results = self.referenced(statement)
                statements += loads + values
                stores = stores + results
            statements += [statement, *stores]
        node.statements = statements

    def referenced(self, statement):
        """The variables for the views that the call of ``statement`` may write through a reference, and their stores."""
        loads, stores = [], []
        called = _called(statement)
        if called is None:
            return loads, stores
        for position in sorted(self.writable.get(call_name(called), ())):
            if position >= len(called.arguments):
                continue
            place = called.arguments[position]
            cast, name = _dereferenced(place), _written_variable(place)
            if cast is None or name not in self.locals or not is_pure(place):
                continue
            if not self.is_only_reference(statement, called, name):
                # Another argument can name the same variable, which sees the writes as they happen.
                continue
            view = self.unused(f"{name}_view")
            kind = clone(cast.target_type.pointee_type)
            loads.append(A.VariableNode(view, kind, initial_value=clone(place)))
            stores.append(_store(place, A.IdentifierNode(view)))
            set_child(called, "arguments", position, A.IdentifierNode(view))
        return loads, stores

    def copies(self, statement, rest):
        """The arrays for the views that ``statement`` passes on, which reads them from then on, and their stores.

        ``rest`` is the statement and what follows it in its block. An array that the called function may write to is
        stored in the variable again behind the call.
        """
        made, stores = [], []
        declares = _declares_pointer(statement)
        for parent, field, key, cast in _views(statement):
            count = self.count(cast)
            if count is None:
                continue
            if declares and _only_dereferenced(self.function, statement.name):
                continue
            array = _viewed_name(cast)
            read = self.only_read(rest if declares else [statement], array, ())
            if not read and (declares or not self.returns_first(statement, array)):
                continue
            name = self.unused(f"{array}_view")
            kind = A.ArrayType(clone(cast.target_type.pointee_type), _int(count))
            made.append(A.VariableNode(name, kind))
            for index in range(count):
                copied = A.ArrayAccessNode(A.IdentifierNode(name), _int(index))
                element = A.ArrayAccessNode(clone(cast), _int(index))
                made.append(A.AssignmentNode(copied, element))
                if not read:
                    stores.append(_store(element, copied))
            set_child(parent, field, key, A.IdentifierNode(name))
        return made, stores

    def returns_first(self, statement, name):
        """Whether the call that ``statement`` consists of is done with the variable ``name`` when it returns.

        The function must not hand the pointer on, as its result or in a structure.
        """
        called = _called(statement)
        found = self.functions.get(call_name(called)) if called is not None else None
        if not found or not self.is_only_reference(statement, called, name):
            return False
        return all(
            isinstance(function.return_type, (A.PrimitiveType, A.VectorType))
            for function in found
        )

    def is_only_reference(self, statement, called, name):
        """Whether ``statement`` names the variable once, apart from the values that it gives the function ``called``."""
        writable = self.writable.get(call_name(called), ())
        values = [
            argument
            for position, argument in enumerate(called.arguments)
            if position not in writable and is_pure(argument)
        ]
        return _named(statement, name) - sum(_named(v, name) for v in values) == 1

    def unused(self, name):
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    def count(self, cast):
        """How many elements the view ``cast`` of a private array has, or ``None``."""
        name = _viewed_name(cast)
        declared = self.scope.lookup(name) if name in self.locals else None
        if not isinstance(
            declared, (A.ArrayType, A.PrimitiveType, A.VectorType)
        ) and not (self.structures and isinstance(declared, A.NamedType)):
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
        """Check writes in the lifetime of the copy, including through pointers saved before it."""
        key = id(self.function)
        if key not in self.aliases:
            self.aliases[key] = _pointer_aliases(self.function.body)
        aliases = self.aliases[key]
        names = {name}
        pending = [name]
        while pending:
            for target in aliases.get(pending.pop(), ()):
                if target is None:
                    return False  # An address stored outside a named local.
                if target not in names:
                    names.add(target)
                    pending.append(target)
        return all(self.reads(root, names, calls) for root in roots)

    def reads(self, node, names, calls):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not self.reads(child, names, calls):
                return False
            if _is_pointer(_base(child), names) and not self.is_read(
                node, field, key, child, names, calls
            ):
                return False
        return True

    def is_read(self, node, field, key, child, names, calls):
        """Whether a use of an address or a place in the aliased memory is read-only."""
        pointer = _is_pointer(child, names)
        if isinstance(node, A.AssignmentNode):
            if field == "target":
                # A pointer may move.
                return isinstance(child, A.IdentifierNode) and node.operator in _MOVES
            return not pointer
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            return isinstance(child, A.IdentifierNode)
        if isinstance(node, A.VariableNode):
            # Any later write through the declared alias is checked above.
            return not pointer or node.name in names
        if isinstance(node, A.FunctionCallNode):
            if field != "arguments":
                return not pointer
            if pointer:
                return self.parameter_is_read(node, key, calls)
            # A call can change an element passed by reference even when the
            # expression at the call site is just an ordinary subscript.
            return key not in self.writable.get(call_name(node), ())
        return not pointer or not isinstance(node, (A.ReturnNode, A.MemberAccessNode))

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


def _pointer_aliases(body):
    """Potential aliases over the whole function, including outer blocks and inferred locals."""
    aliases = {}
    for node in _nodes(body):
        if isinstance(node, A.VariableNode):
            name, value = node.name, node.initial_value
        elif isinstance(node, A.AssignmentNode) and node.operator == "=":
            name = (
                node.target.name if isinstance(node.target, A.IdentifierNode) else None
            )
            value = node.value
        else:
            continue
        for source in _pointer_sources(value):
            aliases.setdefault(source, set()).add(name)
    return aliases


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
            if isinstance(child, A.PointerReinterpretNode) and _viewed_name(child):
                yield parent, field, key, child


def _store(place, value):
    return A.ExpressionStatementNode(A.AssignmentNode(clone(place), clone(value)))


def _named(statement, name):
    """How often ``statement`` names the variable ``name``."""
    return sum(
        isinstance(node, A.IdentifierNode) and node.name == name
        for node in _nodes(statement)
    )


def _called(statement):
    """The call that ``statement`` consists of, or whose value it stores."""
    node = statement
    if isinstance(node, A.ExpressionStatementNode):
        node = node.expression
    if isinstance(node, A.AssignmentNode):
        node = node.value
    elif isinstance(node, A.VariableNode):
        node = node.initial_value
    return node if isinstance(node, A.FunctionCallNode) else None


def _dereferenced(place):
    """The cast that ``*(uint*) p`` or ``((uint*) p)[i]`` reads through, or ``None``."""
    if isinstance(place, A.UnaryOpNode) and place.operator == "*":
        pointer = place.operand
    elif isinstance(place, A.ArrayAccessNode):
        pointer = place.array_expr
    else:
        return None
    return pointer if isinstance(pointer, A.PointerReinterpretNode) else None


def _written_variable(place):
    """The variable whose memory the pointer cast of ``place`` names, or ``None``."""
    cast = _dereferenced(place)
    source = None if cast is None else cast.expression
    if isinstance(source, A.UnaryOpNode) and source.operator == "&":
        source = _base(source.operand)
    return source.name if isinstance(source, A.IdentifierNode) else None


def _viewed_name(cast):
    """The array or, behind ``&``, the structure whose address ``cast`` reads as another type."""
    source = cast.expression
    if isinstance(source, A.UnaryOpNode) and source.operator == "&":
        source = source.operand
    return source.name if isinstance(source, A.IdentifierNode) else None


def _pointer_sources(node):
    """Names that can supply the address held by this expression."""
    if isinstance(node, A.IdentifierNode):
        yield node.name
    elif isinstance(node, A.PointerReinterpretNode):
        yield from _pointer_sources(node.expression)
    elif isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
        yield from _pointer_sources(node.left)
        yield from _pointer_sources(node.right)
    elif isinstance(node, A.TernaryOpNode):
        yield from _pointer_sources(node.true_expr)
        yield from _pointer_sources(node.false_expr)
    elif isinstance(node, A.UnaryOpNode):
        if node.operator == "&":
            yield from _pointer_sources(_base(node.operand))
        elif node.operator in ("++", "--"):
            yield from _pointer_sources(node.operand)


def _is_pointer(node, names):
    """Whether the expression points into the memory of one of the given names."""
    if isinstance(node, A.IdentifierNode):
        return node.name in names
    return any(name in names for name in _pointer_sources(node))


def _base(node):
    """The expression from which a place or an address is selected."""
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
            return node


def copy_private_views(program, target, source="") -> None:
    """Give each view of a local array that ``program`` passes to a function an array of its own type."""
    target = str(target or "").lower()
    if target in _NATIVE_POINTERS or target == str(source or "").lower() == "metal":
        return
    if not any(_has_casts(f) for f in iter_functions(program)):
        return
    layouts = _Layouts(program, layout_rules(source), packs_vectors(source), False)
    _Copies(program, layouts, target).run_program()
