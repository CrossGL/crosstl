"""How :class:`~.memory_pointer_rewrite.InstanceWriter` writes the accesses of views (:mod:`.memory_views`)."""

from __future__ import annotations

import copy

from .. import ast as A
from ..renames import renamed
from .hub_types import call_name, is_pure_callee, type_from_node
from .memory_places import (
    NULL,
    Buffer,
    Choice,
    Element,
    Scaled,
    Slot,
    _NeedsGlobal,
    array_elements,
    literal_int,
)
from .memory_views import (
    SIGNLESS_ATOMICS,
    ViewLeaf,
    ViewWords,
    _NeedsView,
    _ViewError,
    _WordsNeeded,
    atomic_argument_count,
    converted,
    holds_union,
    lanes_of,
    spelling,
    vector_spelling,
    word_kind,
)
from .rewrite import call, is_pure

__all__ = ["ViewWriter", "_PointerFormError", "slots_in"]

_LVALUES = (
    A.IdentifierNode,
    A.ArrayAccessNode,
    A.MemberAccessNode,
    A.PointerAccessNode,
    A.SwizzleNode,
)
_INCREMENTS = {"++": "+", "--": "-"}


class _PointerFormError(Exception):
    """A use of a pointer that has no form as memory and indices."""


class _UnnamedBuffers(Exception):
    """Two parameters of a function that may be one buffer, which names the buffers themselves would tell."""


def slots_in(terms):
    """The slots the sum ``terms`` reads."""
    found = set()
    for _, term in terms:
        if isinstance(term, Slot):
            found.add(term)
        elif isinstance(term, Element):
            found.add(term.slot)
        elif isinstance(term, Scaled):
            found |= slots_in(term.terms)
        elif isinstance(term, Choice):
            found |= slots_in(term.when_true) | slots_in(term.when_false)
    return found


# The unsigned integer of each size in bytes.
_PIECES = {1: "uint8", 2: "uint16", 4: "uint"}


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _element(node, name, count):
    """The element that the call ``node`` of the buffer function ``name`` accesses, or ``None``."""
    if (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) == name
        and len(node.arguments) == count
    ):
        return A.ArrayAccessNode(*node.arguments[:2])
    return None


def _loaded_place(node):
    """``b[i].member`` for the read ``buffer_load(b, i).member``, which needs no other part of the element."""
    if isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode)):
        member = isinstance(node, A.MemberAccessNode)
        inner = node.object_expr if member else node.array_expr
        place = _loaded_place(inner)
        if place is inner:
            return node
        if member:
            return A.MemberAccessNode(place, node.member)
        return A.ArrayAccessNode(place, node.index_expr)
    return _element(node, "buffer_load", 2) or node


def _repeatable(term):
    """Whether evaluating the index ``term`` twice does what evaluating it once does."""
    if not isinstance(term, A.ASTNode):
        return True
    return is_pure(term) or all(
        call_name(node) == "buffer_load" or is_pure_callee(call_name(node))
        for node in (term, *term.walk())
        if isinstance(node, (A.FunctionCallNode, A.AssignmentNode, A.UnaryOpNode))
        and getattr(node, "operator", "") not in ("-", "+", "~", "!")
    )


def local_words(lowering, name, declared):
    """The array of 32-bit words that holds the local variable ``name`` of type ``declared``."""
    types, element, count = lowering.types, declared, 1
    if types.is_array(declared):
        element = types.element(declared)
        count = literal_int(declared.size)
    if count is None or element is None:
        raise _PointerFormError(name)
    views = lowering.views
    try:
        size = count * views.stride(views.shape(element))
    except _ViewError as error:
        raise _PointerFormError(name) from error
    scalar = type_from_node(element)
    one_word = scalar is not None and scalar.bits == 32
    word = {"f": "float", "i": "int"}.get(scalar.kind if one_word else "")
    return A.ArrayType(A.PrimitiveType(word or "uint"), _int(-(-size // 4)))


def _is_plain(term):
    """Whether the index ``term`` reads no memory and has no side effects, so that it may be written twice."""
    if isinstance(term, Scaled):
        return all(_is_plain(part) for _sign, part in term.terms)
    if not isinstance(term, A.ASTNode):
        return isinstance(term, Slot)
    return is_pure(term) and not any(
        isinstance(node, A.ArrayAccessNode)
        or call_name(node) == "buffer_load"
        or (isinstance(node, A.UnaryOpNode) and node.operator == "*")
        for node in (term, *term.walk())
    )


def _statement(node):
    return node if isinstance(node, A.BlockNode) else A.ExpressionStatementNode(node)


class ViewWriter:
    """The part of ``InstanceWriter`` that reads and writes viewed memory."""

    def viewed_place(self, node):
        """The place in a view that the expression ``node`` reads, or ``None``."""
        if not self.lowering.viewed:
            return None
        node = _loaded_place(node)
        if not isinstance(node, _LVALUES) and not (
            isinstance(node, A.UnaryOpNode) and node.operator == "*"
        ):
            return None
        place = self.lowering.place(self.instance, node)
        return place if place is not None and place.viewed else None

    def _leaf(self, place):
        try:
            return self.lowering.views.leaf(place)
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error

    def _sum(self, terms, offset):
        """The ``int`` sum of ``(factor, term)`` pairs and a constant."""
        total = None
        for factor, term in terms:
            if self.lowering.is_zero(term):
                continue
            value = self._term(term)
            if abs(factor) != 1:
                value = A.BinaryOpNode(value, "*", _int(abs(factor)))
            if total is None:
                total = value if factor > 0 else A.UnaryOpNode("-", value)
            else:
                total = A.BinaryOpNode(total, "+" if factor > 0 else "-", value)
        if total is None:
            return _int(offset)
        if offset:
            total = A.BinaryOpNode(total, "+" if offset > 0 else "-", _int(abs(offset)))
        return total

    def _address(self, leaf):
        """The byte address of ``leaf`` as a ``uint``."""
        total = self._sum(leaf.terms, leaf.offset)
        constant = literal_int(total)
        if constant is not None and constant >= 0:
            return _uint(constant)
        return call("uint", [total])

    def _word(self, place, leaf):
        """The word that holds the 32-bit scalar ``leaf``."""
        name = place.root
        if place.space != "global":
            name = renamed(self.renames, name)
        else:
            self.lowering.in_words.add(name)
        memory = A.IdentifierNode(name)
        terms = tuple((f, t) for f, t in leaf.terms if not self.lowering.is_zero(t))
        leaf = leaf._replace(terms=terms)
        aligned = ViewWords.word(leaf)
        block = place.space == "global" and place.root in self.lowering.views.blocks
        whole = not block and not isinstance(self._memory(place), (Buffer, A.ArrayType))
        if aligned is None:
            if whole:
                raise _PointerFormError(name)
            index = A.BinaryOpNode(self._address(leaf), ">>", _uint(2))
            return A.ArrayAccessNode(memory, index)
        terms, offset = aligned
        if block:
            word = leaf._replace(terms=terms, offset=offset)
            if not terms:
                register = A.ArrayAccessNode(memory, _int(offset // 4))
                return A.MemberAccessNode(register, "xyzw"[offset % 4])
            index = self._address(word)
            register = A.BinaryOpNode(index, ">>", _uint(2))
            lane = A.BinaryOpNode(copy.deepcopy(index), "&", _uint(3))
            return A.ArrayAccessNode(A.ArrayAccessNode(memory, register), lane)
        if whole:
            if terms or offset:
                raise _PointerFormError(name)
            return memory
        whole = len(terms) == 1 and not offset and terms[0][0] == 1
        if whole and isinstance(terms[0][1], A.ASTNode):
            return A.ArrayAccessNode(memory, self.node(terms[0][1]))
        return A.ArrayAccessNode(
            memory, self._address(leaf._replace(terms=terms, offset=offset))
        )

    def _memory(self, place):
        """The declared type of the memory ``place`` is in."""
        if place.space == "global":
            return self.lowering.globals[place.root]
        binding = self.instance.bindings.get(place.root)
        if binding is not None and binding.kind == "shared" and place.viewed:
            # Several pointer arguments into one local array share a single inout parameter. Its
            # declaration and every access must use the same storage as the caller.
            declared = self.instance.types[place.root]
            if word_kind(declared) is not None:
                return declared
            if isinstance(declared, A.VectorType):
                # Keep addresses into vectors for targets that can take them directly.
                raise _PointerFormError(place.root)
            return local_words(self.lowering, place.root, declared)
        if place.root not in self.info.storage:
            # A parameter that takes an array of the caller, which keeps the caller's type.
            raise _PointerFormError(place.root)
        declared = self.info.storage[place.root][1]
        if place.space != "local" or word_kind(declared) is not None:
            return declared
        if any(parameter.name == place.root for parameter in self.info.parameters):
            raise _PointerFormError(place.root)
        return local_words(self.lowering, place.root, declared)

    def _kind(self, place):
        if place.space == "entry":
            # Only the functions a view calls name their memory, and those need it at module scope.
            raise _NeedsGlobal(self.info, place.root)
        memory = self._memory(place)
        if place.space == "local":
            return word_kind(memory)
        return self.lowering.word_kind(place.root, memory)

    @staticmethod
    def _need_words(place, leaf, kind):
        """Ask for words where the 32-bit scalar ``leaf`` is in a buffer that keeps its own smaller elements."""
        if ViewWords.is_word(leaf) and not isinstance(kind, str):
            raise _WordsNeeded(place.root)

    def declared_words(self, node):
        """The statements that declare a viewed variable whose elements are no words, or ``None`` for another."""
        if (id(self.info.function), node.name) not in self.lowering.viewed:
            return None
        if word_kind(node.var_type) is not None:
            return None
        variable = A.IdentifierNode(node.name)
        words = self._memory(self.lowering.place(self.instance, variable))
        declared = [
            A.VariableNode(renamed(self.renames, node.name), words, None),
        ]
        if node.initial_value is None:
            return declared
        given = [(variable, node.initial_value)]
        if self.lowering.types.is_array(node.var_type):
            count = literal_int(node.var_type.size)
            values = array_elements(node.initial_value)
            if len(values) != count:
                raise _PointerFormError(node.name)
            given = [
                (A.ArrayAccessNode(variable, _int(index)), value)
                for index, value in enumerate(values)
            ]
        for element, value in given:
            written = A.AssignmentNode(element, value, "=")
            declared += self.stored(A.ExpressionStatementNode(written))
        return declared

    def _helper(self, action, place, kind, shape):
        if place.space != "global":
            raise _PointerFormError(place.root)
        try:
            return self.lowering.views.helper(action, place.root, kind, shape)
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error

    def _which(self, place):
        """The number of the memory that ``place`` is in."""
        return self.integer(place.which)

    def _kinds(self, place):
        """``[(memory, number, word kind)]`` of the memories ``place`` may be in, for a helper to choose from."""
        lowering = self.lowering
        return [
            (
                name,
                lowering.number(name).value,
                lowering.word_kind(name, lowering.globals[name]),
            )
            for name in place.members
            if name is not None
        ]

    def _choosing_helper(self, action, place, shape):
        try:
            return self.lowering.views.choosing_helper(
                action, place.root, self._kinds(place), shape
            )
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error

    def points_somewhere(self, place):
        """Whether the pointer ``place`` is not null."""
        if self.lowering.null_choice and not place.members:
            raise _PointerFormError(place.root)
        if None not in place.members:
            return A.LiteralNode(place.space != NULL, A.PrimitiveType("bool"))
        return A.BinaryOpNode(self._which(place), "!=", _int(0))

    def load(self, place):
        """The value at ``place``."""
        if self.lowering.types.is_array(place.type):
            return self._array(place)
        if place.members:
            leaf = self._leaf(place)
            name = self._choosing_helper("load", place, leaf.shape)
            value = call(name, [self._which(place), self._address(leaf)])
            return A.MemberAccessNode(value, leaf.swizzle) if leaf.swizzle else value
        return self._loaded(place, self._leaf(place), self._kind(place))

    def _array(self, place):
        """The variable ``place`` as a whole, which a function takes a copy of."""
        declared = self._memory(place) if place.space != "entry" else None
        if place.viewed and place.space != "local" and not place.members:
            leaf = self._leaf(place)
            if leaf.shape.form == "array" and leaf.shape.count:
                return self._loaded(place, leaf, self._kind(place))
        if place.members or not self.lowering.types.same(declared, place.type):
            raise _PointerFormError(f"a copy of the array '{place.root}'")
        name = place.root
        return A.IdentifierNode(
            name if place.space == "global" else renamed(self.renames, name)
        )

    def _loaded(self, place, leaf, kind):
        self._need_words(place, leaf, kind)
        # A word of a constant block takes its index twice, for the register and for the component.
        block = place.space == "global" and place.root in self.lowering.views.blocks
        if ViewWords.is_word(leaf) and not (
            block and not all(_is_plain(term) for _factor, term in leaf.terms)
        ):
            return converted(leaf.shape.kind, kind, self._word(place, leaf))
        if place.space == "local":
            return self._part(place, leaf, kind)
        name = self._helper("load", place, kind, leaf.shape)
        value = call(name, [self._address(leaf)])
        return A.MemberAccessNode(value, leaf.swizzle) if leaf.swizzle else value

    def _lane_names(self, leaf):
        """The components of the vector ``leaf`` at an address that may be written several times, or ``""``."""
        if leaf.shape.form not in ("vector", "opaque"):
            return ""
        if not all(_repeatable(term) for _factor, term in leaf.terms):
            return ""
        return "xyzw"[: lanes_of(leaf.shape) or 0]

    def _part(self, place, leaf, kind):
        """The scalar ``leaf``, smaller than a word, of a local variable, or the vector of scalars at its place."""
        lanes, views = self._lane_names(leaf), self.lowering.views
        if leaf.swizzle:
            if not lanes:
                raise _PointerFormError(place.root)
            lanes, leaf = leaf.swizzle, leaf._replace(swizzle="")
        if len(lanes) > 1:
            parts = [self._loaded(place, views.component(leaf, c), kind) for c in lanes]
            return call(vector_spelling(leaf.shape, len(lanes)), parts)
        name, word, address = self._part_access("load", place, leaf)
        return call(name, [converted("u", kind, word), address])

    def _part_access(self, action, place, leaf):
        """The function for the part ``leaf`` of a local word, the word, and the part's address."""
        try:
            name = self.lowering.views.part_helper(action, leaf.shape)
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error
        word = A.IdentifierNode(renamed(self.renames, place.root))
        address = self._address(leaf)
        if isinstance(self._memory(place), A.ArrayType):
            if not all(_repeatable(term) for _factor, term in leaf.terms):
                raise _PointerFormError("an index with side effects")
            index = A.BinaryOpNode(copy.deepcopy(address), ">>", _uint(2))
            word = A.ArrayAccessNode(word, index)
        return name, word, address

    def _store_part(self, place, leaf, kind, value):
        """The statements that write ``value`` to the part ``leaf`` of a local variable."""
        lanes = self._lane_names(leaf)
        if len(lanes) > 1:
            whole = leaf._replace(swizzle=lanes)
            return [self._store_components(place, whole, kind, value)]
        if not all(_repeatable(term) for _factor, term in leaf.terms):
            before, leaf = self._pinned(leaf)
            written = self._store_part(place, leaf, kind, value)
            return [A.BlockNode([*before, *map(_statement, written)])]
        name, word, address = self._part_access("store", place, leaf)
        value = call(spelling(leaf.shape), [value])
        stored = call(name, [converted("u", kind, word), address, value])
        return [A.AssignmentNode(copy.deepcopy(word), converted(kind, "u", stored))]

    # Stores -------------------------------------------------------------------------------------------------------

    def stored(self, node):
        """The statements that write a view in place of ``node``, or ``None`` for another node."""
        statement = isinstance(node, A.ExpressionStatementNode)
        node = node.expression if statement else node
        if isinstance(node, A.AssignmentNode):
            target, value, operator = node.target, node.value, node.operator[:-1]
        elif isinstance(node, A.UnaryOpNode) and node.operator in _INCREMENTS:
            target, value, operator = node.operand, None, _INCREMENTS[node.operator]
        elif _element(node, "buffer_store", 3) is not None:
            target, value = _element(node, "buffer_store", 3), node.arguments[2]
            operator = ""
        else:
            return self._copied_back(node) if statement else None
        place = self.viewed_place(target)
        if place is None:
            return None
        copied = (
            value is not None and not operator and self._copied_in_pieces(place, value)
        )
        if copied:
            return [_statement(copied)] if statement else [copied]
        value = _int(1) if value is None else self.node(value)
        if place.members:
            written = self._stored_in_one(place, target, operator, value)
            return [_statement(w) for w in written] if statement else written
        leaf, kind = self._leaf(place), self._kind(place)
        if ViewWords.is_word(leaf) and leaf.shape.kind == kind:
            word = self._word(place, leaf)
            written = [A.AssignmentNode(word, value, f"{operator}=")]
        else:
            before = []
            if operator:
                if not is_pure(target):
                    before, leaf = self._pinned(leaf)
                current = self._loaded(place, leaf, kind)
                value = A.BinaryOpNode(current, operator, value)
            written = self._store(place, leaf, kind, value)
            if before:
                written = [A.BlockNode([*before, *map(_statement, written)])]
        if not statement:
            return written
        return [_statement(w) for w in written]

    def stored_value(self, node):
        """The write of a view whose value ``node`` is used, or ``None`` for another node.

        Only the write of a whole word keeps its value: a part is written as the word that holds it.
        """
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in _INCREMENTS:
            target = node.operand
        else:
            return None
        place = self.viewed_place(target)
        if place is None:
            return None
        leaf = None if place.members else self._leaf(place)
        kind = None if leaf is None else self._kind(place)
        if leaf is not None:
            self._need_words(place, leaf, kind)
        if leaf is None or not ViewWords.is_word(leaf) or leaf.shape.kind != kind:
            raise _PointerFormError(f"the value of a write of {place.root}")
        word = self._word(place, leaf)
        if isinstance(node, A.UnaryOpNode):
            return A.UnaryOpNode(node.operator, word, node.is_postfix)
        return A.AssignmentNode(word, self.node(node.value), node.operator)

    def _copied_in_pieces(self, place, value):
        """The block that writes the structure ``value`` of a view to ``place``, or ``None`` if a value can hold it.

        A target may have no declaration for a union, and the functions that store a structure write to buffers, not
        to the words of a local variable. Such a structure is copied piece by piece, where a piece is as large as its
        alignment.
        """
        source = self.viewed_place(value)
        if source is None:
            return None
        whole = self._leaf(place).shape
        if not holds_union(whole) and (
            place.space != "local" or whole.form != "struct"
        ):
            return None
        views, shape = self.lowering.views, self._leaf(source).shape
        if shape != self._leaf(place).shape:
            return None
        alignment = min(views.alignment(shape), 4)
        piece = views.shape(A.PrimitiveType(_PIECES[alignment]))
        taken = set(self.names) | self.info.declared
        names = []
        for base in ("to_byte", "from_byte", "piece"):
            names.append(self._unique(base, taken))
            taken.add(names[-1])
        steps = []
        for name, end in zip(names, (place, source)):
            leaf = self._leaf(end)
            start = self._sum(leaf.terms, leaf.offset)
            steps.append(A.VariableNode(name, A.PrimitiveType("int"), start))
        to, start = (
            ViewLeaf(
                piece, ((1, A.IdentifierNode(name)), (1, A.IdentifierNode(names[2]))), 0
            )
            for name in names[:2]
        )
        if source.members:
            load = self._choosing_helper("load", source, piece)
            loaded = call(load, [self._which(source), self._address(start)])
        else:
            loaded = self._loaded(source, start, self._kind(source))
        if place.members:
            self.refuse_read_only(place)
            store = self._choosing_helper("store", place, piece)
            written = [call(store, [self._which(place), self._address(to), loaded])]
        else:
            written = self._store(place, to, self._kind(place), loaded)
        index = A.IdentifierNode(names[2])
        steps.append(
            A.ForNode(
                A.VariableNode(names[2], A.PrimitiveType("int"), _int(0)),
                A.BinaryOpNode(index, "<", _int(views.stride(shape))),
                A.AssignmentNode(copy.deepcopy(index), _int(alignment), "+="),
                A.BlockNode([_statement(w) for w in written]),
            )
        )
        return A.BlockNode(steps)

    def refuse_read_only(self, place):
        """Raise where ``place`` may be in a buffer that shaders only read."""
        if place.space not in ("global", "entry"):
            return  # A local variable can have the name of another kernel's buffer.
        for name in place.members or (place.root,):
            memory = self.lowering.globals.get(name)
            if place.space == "entry":
                memory = self.info.storage.get(name, (None, None))[1]
            if isinstance(memory, Buffer) and not memory.spelling.startswith("RW"):
                raise _PointerFormError(name)

    def _stored_in_one(self, place, target, operator, value):
        """The statements that write ``value`` to ``place``, which may be in one of several memories."""
        leaf = self._leaf(place)
        if leaf.swizzle or operator and not is_pure(target):
            raise _PointerFormError(place.root)
        self.refuse_read_only(place)
        if operator:
            value = A.BinaryOpNode(self.load(place), operator, value)
        if leaf.shape.form not in ("struct", "array", "matrix"):
            value = call(spelling(leaf.shape), [value])
        name = self._choosing_helper("store", place, leaf.shape)
        return [call(name, [self._which(place), self._address(leaf), value])]

    def _copied_back(self, node):
        """The block that calls ``node`` with copies of the views its ``out`` and ``inout`` parameters write."""
        written = self._written_views(node)
        if not written:
            return None
        used = set(self.names) | self.info.declared
        declarations, stores, arguments = [], [], list(node.arguments)
        for index in written:
            place = self.viewed_place(arguments[index])
            if not isinstance(place.type, A.TypeNode) or isinstance(
                place.type, A.ArrayType
            ):
                raise _PointerFormError(str(call_name(node)))
            copied = A.IdentifierNode(self._unique("passed", used))
            if place.members:
                if not is_pure(arguments[index]):
                    raise _PointerFormError(str(call_name(node)))
                pinned, loaded = [], self.load(place)
                stores += self._stored_in_one(place, arguments[index], "", copied)
            else:
                pinned, leaf = self._pinned(self._leaf(place), used)
                kind = self._kind(place)
                loaded = self._loaded(place, leaf, kind)
                stores += self._store(place, leaf, kind, copied)
            local = A.VariableNode(copied.name, copy.deepcopy(place.type), loaded)
            declarations += [*pinned, local]
            arguments[index] = copied
        passed, node.arguments = node.arguments, arguments
        try:
            called = _statement(self.node(node))
        finally:
            node.arguments = passed
        return [A.BlockNode([*declarations, called, *map(_statement, stores)])]

    def _pinned(self, leaf, used=None):
        """``leaf`` at an address a new local holds, and the statement that declares it."""
        if len(leaf.terms) == 1 and id(leaf.terms[0][1]) in self.pinned:
            return [], leaf
        if used is None:
            used = set(self.names) | self.info.declared
        name = self._unique("place", used)
        local = A.VariableNode(
            name, A.PrimitiveType("int"), self._sum(leaf.terms, leaf.offset)
        )
        address = A.IdentifierNode(name)
        self.pinned[id(address)] = address
        return [local], leaf._replace(terms=((1, address),), offset=0)

    def _store(self, place, leaf, kind, value):
        self._need_words(place, leaf, kind)
        shape = leaf.shape
        if ViewWords.is_word(leaf):
            if shape.kind != kind:
                value = call(spelling(shape), [value])
                value = converted(kind, shape.kind, value)
            return [A.AssignmentNode(self._word(place, leaf), value)]
        if leaf.swizzle:
            return [self._store_components(place, leaf, kind, value)]
        if place.space == "local":
            return self._store_part(place, leaf, kind, value)
        if shape.form not in ("struct", "array", "matrix"):
            value = call(spelling(shape), [value])
        name = self._helper("store", place, kind, shape)
        return [call(name, [self._address(leaf), value])]

    def _store_components(self, place, leaf, kind, value):
        """A block that writes the components ``leaf.swizzle`` selects, one by one."""
        if len(set(leaf.swizzle)) != len(leaf.swizzle):
            raise _PointerFormError("a repeated component")
        before, at = self._pinned(leaf)
        name_of_type = vector_spelling(leaf.shape, len(leaf.swizzle))
        name = self._unique("written", set(self.names) | self.info.declared)
        statements = [
            *before,
            A.VariableNode(
                name, A.NamedType(name_of_type), call(name_of_type, [value])
            ),
        ]
        for index, component in enumerate(leaf.swizzle):
            part = self.lowering.views.component(at, component)
            written = A.MemberAccessNode(A.IdentifierNode(name), "xyzw"[index])
            statements.extend(map(_statement, self._store(place, part, kind, written)))
        return A.BlockNode(statements)

    # Other uses ---------------------------------------------------------------------------------------------------

    def compared(self, operator, left, right):
        """The comparison or difference of two pointers into one view."""
        if len(left.path) != 3 or len(right.path) != 3:
            raise _PointerFormError("a comparison of pointers inside an element")
        stride = self.lowering.views.stride(
            self.lowering.views.shape(left.path[0][1].type)
        )
        sides = [
            (*place.path[1][1], ("+", Scaled(place.path[2][1], stride)))
            for place in (left, right)
        ]
        compared = A.BinaryOpNode(
            *[self.integer(sides[0]), operator, self.integer(sides[1])]
        )
        if left.members and operator in ("==", "!="):
            same = A.BinaryOpNode(self._which(left), operator, self._which(right))
            return A.BinaryOpNode(same, "&&" if operator == "==" else "||", compared)
        if operator != "-":
            return compared
        return A.BinaryOpNode(compared, "/", _int(stride))

    def _written_views(self, node):
        """The indices of the arguments of ``node`` that are views and that ``out`` or ``inout`` parameters write."""
        if not self.lowering.viewed or not isinstance(node, A.FunctionCallNode):
            return []
        written = set()
        for callee in self.lowering.by_name.get(call_name(node), ()):
            for index, (parameter, _) in enumerate(
                zip(callee.parameters, node.arguments)
            ):
                qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
                if index not in callee.kinds and qualifiers & {"out", "inout"}:
                    written.add(index)
        return [
            index
            for index in sorted(written)
            if self.viewed_place(node.arguments[index]) is not None
        ]

    def check_arguments(self, node):
        """Refuse a view passed to a parameter that writes it, which a statement of its own copies back."""
        if self._written_views(node):
            raise _PointerFormError(str(call_name(node)))

    def length(self, node):
        """``view.length()``, or the element count of a buffer: how many elements the memory after it holds."""
        callee = node.function
        if isinstance(callee, A.MemberAccessNode) and callee.member == "length":
            memory = callee.object_expr
        else:
            return None
        place = self.lowering.pointer(self.instance, memory)
        if place is None or not place.viewed or not isinstance(place.type, A.TypeNode):
            return None
        if place.members:
            raise _PointerFormError("length")
        declared, kind = self._memory(place), self._kind(place)
        if not isinstance(declared, Buffer):
            raise _PointerFormError("length")
        element = 4 if isinstance(kind, str) else self.lowering.views.stride(kind)
        leaf = self._leaf(place)
        words = A.FunctionCallNode(
            A.MemberAccessNode(A.IdentifierNode(place.root), "length"), []
        )
        size = A.BinaryOpNode(call("uint", [words]), "*", _uint(element))
        if leaf.offset or any(not self.lowering.is_zero(t) for _f, t in leaf.terms):
            size = A.BinaryOpNode(size, "-", self._address(leaf))
        stride = self.lowering.views.stride(leaf.shape)
        return call("int", [A.BinaryOpNode(size, "/", _uint(stride))])

    def atomic(self, node):
        """An atomic built-in on a view, or ``None`` for another call."""
        name = str(call_name(node) or "")
        if not name.startswith("atomic") or not node.arguments:
            return None
        place = self.viewed_place(node.arguments[0])
        if place is None:
            place = self.lowering.pointer(self.instance, node.arguments[0])
            if place is None or not place.viewed:
                self._need_float_words(node)
                return None
        if place.members:
            return self._chosen_atomic(node, name, place)
        leaf, kind = self._leaf(place), self._kind(place)
        if not ViewWords.is_word(leaf):
            return self._wide_atomic(node, name, place, leaf)
        self._need_words(place, leaf, kind)
        mine, arguments = leaf.shape.kind, [self.node(a) for a in node.arguments[1:]]
        word = self._word(place, leaf)
        if mine == kind and not (mine == "f" and self.lowering.float_words):
            return call(name, [word, *arguments])
        if mine == "f" and kind == "u" and place.space == "global":
            return self._float_atomic(node, name, place, leaf, word)
        if "f" in (mine, kind) or name not in SIGNLESS_ATOMICS:
            if mine in "uf" and place.space == "global":
                raise _WordsNeeded(place.root)
            if "f" not in (mine, kind) and place.space == "global":
                return self._signed_atomic(name, place, leaf, word, arguments)
            raise _PointerFormError(name)
        names = {"i": "int", "u": "uint"}
        arguments = [call(names[kind], [call(names[mine], [a])]) for a in arguments]
        result = call(name, [word, *arguments])
        return result if name == "atomicStore" else call(names[mine], [result])

    def _signed_atomic(self, name, place, leaf, word, arguments):
        """The atomic built-in ``name`` on a signed integer that is a ``uint`` word of a buffer."""
        indexed = isinstance(word, A.ArrayAccessNode)
        try:
            helper = self.lowering.views.atomic_helper(name, place.root, indexed, "i")
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error
        return call(helper, [self._address(leaf), *arguments])

    def _chosen_atomic(self, node, name, place):
        """The atomic built-in ``name`` on a word of one of several buffers, which a function chooses."""
        leaf, lowering = self._leaf(place), self.lowering
        given = node.arguments[1:]
        if not ViewWords.is_word(leaf) or len(given) != atomic_argument_count(name):
            raise _PointerFormError(name)
        mine, memories = leaf.shape.kind, []
        for memory, number, kind in self._kinds(place):
            floats = mine == "f" and lowering.float_words
            if kind != mine or floats:
                if not isinstance(kind, str) or (
                    kind != "u"
                    and ("f" in (mine, kind) or name not in SIGNLESS_ATOMICS)
                ):
                    raise _WordsNeeded(memory)
            declared = lowering.globals[memory]
            indexed = isinstance(declared, (Buffer, A.ArrayType))
            if memory in lowering.views.blocks:
                raise _PointerFormError(name)
            lowering.in_words.add(memory)
            memories.append((memory, number, kind, indexed))
        try:
            helper = lowering.views.choosing_atomic_helper(
                name, place.root, memories, mine
            )
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error
        return call(
            helper,
            [self._which(place), self._address(leaf), *(self.node(a) for a in given)],
        )

    def _wide_atomic(self, node, name, place, leaf):
        """The atomic built-in ``name`` on a 64-bit integer that the program declares with the other sign.

        ``atomic<ulong>*`` over a buffer of ``long`` compares as unsigned, so the buffer takes the type of the atomic.
        That needs every other access to it to be such an atomic: words of 32 bits cannot carry one of 64.
        """
        element = self.lowering.types.element(self._memory(place))
        declared = type_from_node(element) if element is not None else None
        value = type_from_node(place.type)
        if place.space != "global" or any(
            t is None or (t.bits, t.lanes) != (64, 1) or t.kind not in ("i", "u")
            for t in (declared, value)
        ):
            raise _PointerFormError(name)
        if self.lowering.wide.setdefault(place.root, value.kind) != value.kind:
            raise _PointerFormError(name)
        index = A.BinaryOpNode(self._address(leaf), ">>", _uint(3))
        target = A.ArrayAccessNode(A.IdentifierNode(place.root), index)
        return call(name, [target, *(self.node(a) for a in node.arguments[1:])])

    def _need_float_words(self, node):
        """Ask for ``uint`` words where the atomic built-in ``node`` changes a ``float`` of a buffer, if need be."""
        if not self.lowering.float_words:
            return
        place = self.lowering.place(self.instance, node.arguments[0])
        value = type_from_node(place.type) if place is not None else None
        if value is None or (value.kind, value.bits, value.lanes) != ("f", 32, 1):
            return
        if place.space == "global":
            raise _NeedsView((None, place.root))
        if place.space == "entry" or place.root in self.info.workgroup_locals:
            raise _NeedsGlobal(self.info, place.root)

    def _float_atomic(self, node, name, place, leaf, word):
        """The atomic built-in ``name`` on a ``float`` that is a ``uint`` word of a buffer."""
        arguments = [self.node(argument) for argument in node.arguments[1:]]
        if name == "atomicLoad":
            return call("asfloat", [call(name, [word])])
        if name in ("atomicStore", "atomicExchange") and len(arguments) == 1:
            result = call(name, [word, call("asuint", arguments)])
            parent = self.info.parents.get(id(node))
            unread = isinstance(parent, A.ExpressionStatementNode)
            return result if unread else call("asfloat", [result])
        if len(arguments) != (2 if name == "atomicCompareExchangeWeak" else 1):
            raise _PointerFormError(name)
        try:
            helper = self.lowering.views.atomic_helper(
                name, place.root, isinstance(word, A.ArrayAccessNode)
            )
        except _ViewError as error:
            raise _PointerFormError(str(error)) from error
        return call(helper, [self._address(leaf), *arguments])
