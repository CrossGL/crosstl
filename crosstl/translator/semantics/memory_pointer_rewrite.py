"""The functions :mod:`.memory_pointers` writes: accesses through a pointer index the memory it points into."""

from __future__ import annotations

import copy
from dataclasses import replace

from .. import ast as A
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from .hub_types import INT32, call_name, type_from_node
from .memory_places import (
    INDEX,
    MEMBER,
    NULL,
    Choice,
    Element,
    Scaled,
    Slot,
    Step,
    array_elements,
    is_null_pointer,
    literal_int,
)
from .memory_pointer_views import ViewWriter, _PointerFormError, _UnnamedBuffers
from .memory_views import spelling
from .pointer_addresses import AddressWriter
from .rewrite import _field_plan, is_pure
from .statement_split import header_parts, subtree

__all__ = ["InstanceWriter", "_PointerFormError"]

_STEPS = {"++": "+=", "--": "-="}
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})
# Built-in functions whose pointer arguments C kernels pass on, and CrossGL writes as the variables they change.
_WRITING_BUILTINS = frozenset({"modf", "frexp", "sincos", "fract", "remquo"})


def _int_type():
    return A.PrimitiveType("int")


def _call(name, argument):
    return A.FunctionCallNode(A.IdentifierNode(name), [argument])


def _statement(node):
    return node if isinstance(node, A.BlockNode) else A.ExpressionStatementNode(node)


def _bool(value):
    return A.LiteralNode(value, A.PrimitiveType("bool"))


def _names(root, name):
    """Whether ``root`` names the variable ``name``."""
    return any(getattr(node, "name", None) == name for node in subtree(root))


def _needs_statements(written):
    """Whether the assignments ``written`` cannot stand in a loop's header as one expression."""
    return len(written) > 1 or any(isinstance(item, A.BlockNode) for item in written)


def _reads_value(node, field):
    """Whether the child of ``node`` in ``field`` is used for its value, not as a statement of its own."""
    if isinstance(node, A.CommaExpressionNode):
        return False
    return field == "condition" or isinstance(
        node, (A.ExpressionNode, A.AssignmentNode, A.VariableNode, A.ReturnNode)
    )


# These expressions can contain a store or a step, but cannot themselves
# expand to statements. The exact classes use ordinary dictionary state.
_VALUE_NODES = frozenset(
    {
        A.IdentifierNode,
        A.LiteralNode,
        A.BinaryOpNode,
        A.MemberAccessNode,
        A.ArrayAccessNode,
    }
)


# The operand of each access through a pointer.
_POINTER_FIELDS = {
    A.ArrayAccessNode: "array_expr",
    A.PointerAccessNode: "pointer_expr",
    A.UnaryOpNode: "operand",
}


class InstanceWriter(AddressWriter, ViewWriter):
    """Writes one function instance; ``names`` are the names the program uses."""

    def __init__(self, lowering, instance, names):
        self.lowering, self.instance, self.info = lowering, instance, instance.info
        self.names = names
        self.flags = set()  # The names of the ``bool`` variables that this adds.
        # Conditions with side effects: the locals that hold them, and the ids of the ones that are written in place.
        self.kept_conditions, self.evaluated = {}, set()
        self.slot_names, self.renames, self.pinned = {}, {}, {}
        # Keep the module's names separate. A shader can have one instance
        # per binding, all reserving the same set of module declarations.
        used = set(self.info.declared)
        used.update(self.info.identifiers)
        roots = instance.roots
        for name in sorted(roots & set(self.info.storage)):
            if name not in instance.places:
                self.renames[name] = self._unique(f"{name}_value", used, names)
        for name, place in instance.places.items():
            self._name_slots(name, place, roots, used)

    @staticmethod
    def _unique(base, used, reserved=()):
        name, suffix = base, 1
        while name in used or name in reserved:
            name, suffix = f"{base}_{suffix}", suffix + 1
        used.add(name)
        return name

    def _name_slots(self, name, place, roots, used):
        slots = [terms[0][1] for terms in place.indices]
        binding = self.instance.bindings.get(name)
        keeps_name = binding is not None and (
            binding.kind in ("array", "buffer") or binding.root == name
        )
        for slot in slots:
            if self.lowering.is_zero(slot) or slot in self.slot_names:
                continue
            if slot is not slots[-1]:
                part = "byte" if place.viewed else f"index{slot.position}"
                if place.members and slot is slots[0]:
                    part = "memory"
                self.slot_names[slot] = self._unique(f"{name}_{part}", used, self.names)
            elif (
                keeps_name
                or name in roots
                or name in self.lowering.globals
                or name not in self.info.pointers
            ):
                self.slot_names[slot] = self._unique(f"{name}_offset", used, self.names)
            else:
                self.slot_names[slot] = name

    # The function -------------------------------------------------------------------------------------------------

    def function(self):
        """The instance's function; the original one when nothing in it changes."""
        info, instance = self.info, self.instance
        changes = instance.places or instance.calls or instance.dropped or self.renames
        changes = changes or any(
            (isinstance(node, A.UnaryOpNode) and node.operator == "*")
            or (
                isinstance(node, A.ArrayAccessNode)
                and isinstance(node.array_expr, A.TernaryOpNode)
            )
            for node in info.nodes
        )
        changes = changes or self.lowering.viewed or info.reinterprets
        changes = changes or self.lowering.float_words
        changes = changes or any(map(self.reads_low_bits, info.nodes))
        if not changes and instance.name == info.function.name:
            return info.function
        written = copy.copy(info.function)
        written.annotations = dict(info.function.annotations or {})
        written.name = instance.name
        written.parameters = [
            parameter
            for given in info.parameters
            for parameter in self._declared(given)
        ]
        written.body = self.node(info.function.body)
        return written

    def _declared(self, parameter):
        """The parameters that pass what ``parameter`` passed."""
        name = parameter.name
        binding = self.instance.bindings.get(name)
        if binding is None:
            # Every instance has parameters of its own: a later pass renames them one function at a time.
            own = copy.copy(parameter)
            if name in self.renames:
                own.name = self.renames[name]
            own.annotations = dict(parameter.annotations or {})
            return [own]
        declared = []
        value_type = self.instance.types[name]
        if binding.kind in ("buffer", "view"):
            buffer = A.NamedType(value_type.spelling, [value_type.element])
            layout = list(value_type.layout)
            declared.append(A.ParameterNode(name, buffer, attributes=layout))
        elif binding.kind not in ("global", NULL) and binding.root in ("", name):
            qualifiers = [] if binding.constant or binding.fixed else ["inout"]
            if binding.kind == "shared" and self.instance.places[name].viewed:
                value_type = self._memory(self.instance.places[name])
            declared.append(A.ParameterNode(name, value_type, qualifiers=qualifiers))
        qualifiers = ["inout"] if binding.moved else []
        for terms in [] if binding.indices else self.instance.places[name].indices:
            slot = terms[0][1]
            if slot in self.slot_names:
                index = self.slot_names[slot]
                declared.append(
                    A.ParameterNode(index, _int_type(), qualifiers=qualifiers)
                )
        return declared

    # Indices ------------------------------------------------------------------------------------------------------

    def memory(self, place):
        """The lvalue ``place`` designates."""
        name = place.root
        if place.space != "global" and name in self.renames:
            name = self.renames[name]
        expression = A.IdentifierNode(name)
        for kind, value in place.path:
            if kind == INDEX:
                expression = A.ArrayAccessNode(expression, self._subscript(value))
            elif kind == MEMBER:
                expression = A.MemberAccessNode(expression, value)
            else:
                expression = A.MemberAccessNode(expression, value)
        return expression

    def _subscript(self, terms):
        given = [(sign, t) for sign, t in terms if not self.lowering.is_zero(t)]
        if not given:
            return A.LiteralNode(0, _int_type())
        if (
            len(given) == 1
            and given[0][0] == "+"
            and isinstance(given[0][1], A.ASTNode)
        ):
            return self.node(given[0][1])
        return _call("uint", self.integer(terms))

    def _condition(self, node):
        """The condition ``node`` that chooses an index of a pointer. One with side effects is evaluated once."""
        if id(node) in self.kept_conditions:
            return A.IdentifierNode(self.kept_conditions[id(node)])
        if not is_pure(node):
            if id(node) in self.evaluated:
                raise _PointerFormError("a pointer that a changing condition chooses")
            self.evaluated.add(id(node))
        return self.node(node)

    def _keep_conditions(self, values):
        """The declarations of locals for the conditions with side effects that several of the indices ``values`` have."""
        met, declared = set(), []
        for terms in values:
            for _, term in terms:
                if not isinstance(term, Choice) or is_pure(term.condition):
                    continue
                key = id(term.condition)
                if key in met and key not in self.kept_conditions:
                    used = set(self.names) | self.info.declared | self.flags
                    name = self._unique("chosen", used)
                    self.flags.add(name)
                    value = self.node(term.condition)
                    declared.append(
                        A.VariableNode(name, A.PrimitiveType("bool"), value)
                    )
                    self.kept_conditions[key] = name
                met.add(key)
        return declared

    def integer(self, terms):
        """The ``int`` sum of ``terms``."""
        total = None
        for sign, term in terms:
            if self.lowering.is_zero(term):
                continue
            value = self._term(term)
            if total is None:
                total = value if sign == "+" else A.UnaryOpNode("-", value)
            else:
                total = A.BinaryOpNode(total, sign, value)
        return A.LiteralNode(0, _int_type()) if total is None else total

    def _term(self, term):
        if isinstance(term, Slot):
            return A.IdentifierNode(self.slot_names[term])
        if isinstance(term, Element):
            index = A.IdentifierNode(self.slot_names[term.slot])
            return A.ArrayAccessNode(index, self.node(term.index))
        if isinstance(term, Step):
            index = A.IdentifierNode(self.slot_names[term.slot])
            return A.UnaryOpNode(term.node.operator, index, term.node.is_postfix)
        if isinstance(term, Scaled):
            value, factor = self.integer(term.terms), A.LiteralNode(
                term.factor, _int_type()
            )
            return value if term.factor == 1 else A.BinaryOpNode(value, "*", factor)
        if isinstance(term, Choice):
            condition = self._condition(term.condition)
            sides = [self.integer(side) for side in (term.when_true, term.when_false)]
            return A.TernaryOpNode(condition, *sides)
        value = self.node(term)
        return value if self._is_int(term) else _call("int", value)

    def _is_int(self, term):
        if isinstance(term, A.LiteralNode):
            return isinstance(term.value, int) and (
                getattr(term.literal_type, "name", None) == "int"
            )
        if isinstance(term, A.IdentifierNode):
            declared = self.info.storage.get(term.name, (None, None))[1]
            return declared is not None and type_from_node(declared) == INT32
        return False

    # Nodes --------------------------------------------------------------------------------------------------------

    def node(self, node):
        """``node`` with its pointers written as indices, as a new node."""
        viewed = self.viewed_place(node)
        if viewed is not None:
            return self.load(viewed)
        writer = getattr(self, f"_write_{type(node).__name__}", None)
        written = writer(node) if writer is not None else None
        return self._copied(node) if written is None else written

    def _copied(self, node):
        if type(node) in _VALUE_NODES:
            # The copy is also a snapshot of the original fields. Rewriting
            # these nodes only replaces values under existing keys.
            duplicate = object.__new__(type(node))
            attributes = node.__dict__.copy()
            duplicate.__dict__ = attributes
        else:
            # Extension nodes may have slots or their own copy protocol.
            duplicate = copy.copy(node)
            attributes = dict(vars(node))
        duplicate.annotations = dict(getattr(node, "annotations", None) or {})
        duplicate.parent = None
        copies = {}
        # Reuse the order of structural fields. Only the layout is cached,
        # since the same field can hold a scalar or a child on the next node.
        for field in _field_plan(attributes):
            value = attributes[field]
            # Identifiers, operators and integer literals cannot alias a child.
            if type(value) is str or type(value) is int:
                continue
            key = id(value)
            if key not in copies:
                if isinstance(value, A.ASTNode):
                    copies[key] = self._child(node, field, value)
                elif isinstance(value, list) and any(
                    isinstance(item, A.ASTNode) for item in value
                ):
                    copies[key] = self._children(value, _reads_value(node, field))
                else:
                    continue
            setattr(duplicate, field, copies[key])
        if isinstance(duplicate, A.CommaExpressionNode) and any(
            isinstance(item, A.BlockNode) for item in duplicate.expressions
        ):
            raise _PointerFormError("a pointer that an expression moves in steps")
        if isinstance(duplicate, A.FunctionCallNode):
            duplicate.name = duplicate.function
            duplicate.args = duplicate.arguments
        return duplicate

    def _child(self, node, field, value):
        if type(value) in _VALUE_NODES:
            return self.node(value)
        if _reads_value(node, field):
            kept = self.stored_value(value)
            if kept is not None:
                return kept
        statements = self._statements(value)
        if statements is None:
            return self.node(value)
        if len(statements) == 1:
            return statements[0]
        if isinstance(node, A.ForNode) and field != "body":
            if statements or field != "init":
                raise _PointerFormError(field)
            return None
        return A.BlockNode(statements)

    def _children(self, values, read=False):
        written = []
        for value in values:
            if not isinstance(value, A.ASTNode):
                written.append(value)
                continue
            if type(value) in _VALUE_NODES:
                written.append(self.node(value))
                continue
            kept = self.stored_value(value) if read else None
            if kept is not None:
                written.append(kept)
                continue
            statements = self._statements(value)
            if statements is None:
                written.append(self.node(value))
            else:
                written.extend(statements)
        return written

    def _statements(self, node):
        """The statements that define a pointer's indices in place of ``node``, or ``None`` for another node."""
        if isinstance(node, A.VariableNode) and node.name in self.info.pointers:
            return self._declarations(node)
        if isinstance(node, A.VariableNode):
            words = self.declared_words(node)
            if words is not None:
                return words
        stored = self.stored(node)
        if stored is not None:
            return stored
        if isinstance(node, A.ForNode):
            loop = self._loop(node)
            if loop is not None:
                return loop
        assignment = node
        if isinstance(node, A.ExpressionStatementNode):
            assignment = node.expression
        if isinstance(assignment, A.UnaryOpNode) and assignment.operator in _STEPS:
            # ``p[i]++;`` moves an element, whose index has no name of its own to increment.
            if not isinstance(assignment.operand, A.ArrayAccessNode):
                return None
            assignment = A.AssignmentNode(
                assignment.operand,
                A.LiteralNode(1, _int_type()),
                _STEPS[assignment.operator],
            )
        if not isinstance(assignment, A.AssignmentNode):
            return None
        target = assignment.target
        if isinstance(target, A.ArrayAccessNode):
            target = target.array_expr
            if getattr(target, "name", None) not in self.info.arrays:
                return None
        if not (
            isinstance(target, A.IdentifierNode) and target.name in self.info.pointers
        ):
            return None
        written = self._assignments(assignment)
        if not isinstance(node, A.ExpressionStatementNode):
            return written
        return [
            (
                statement
                if isinstance(statement, A.BlockNode)
                else A.ExpressionStatementNode(statement)
            )
            for statement in written
        ]

    def _loop(self, node):
        """The loop ``node`` whose header starts or moves a pointer that has several indices, or ``None``."""
        started, evaluated = None, set(self.evaluated)
        if isinstance(node.init, A.ASTNode):
            started = self._statements(node.init)
        restarted = started is not None and len(started) != 1
        if not restarted:
            self.evaluated = evaluated  # What is not kept here is written again.
        evaluated = set(self.evaluated)
        steps = [
            (part, self._statements(part)) for part in header_parts(node.update or None)
        ]
        stepped = any(
            written is not None and _needs_statements(written) for _, written in steps
        )
        if not stepped:
            self.evaluated = evaluated
            if not restarted or not started:
                return None
        loop = copy.copy(node)
        if restarted:
            loop.init = None
        else:
            started = []
        if stepped:
            loop.update = None
        written = self.node(loop)
        if stepped:
            updates = []
            for part, statements in steps:
                updates += [self.node(part)] if statements is None else statements
            if not any(isinstance(update, A.BlockNode) for update in updates):
                written.update = A.CommaExpressionNode(updates)
            else:
                # The first pass comes before the first step, and a ``continue`` leads to the next one.
                used = set(self.names) | self.info.declared | self.flags
                first = self._unique("first_pass", used)
                self.flags.add(first)
                started = [
                    *started,
                    A.VariableNode(first, A.PrimitiveType("bool"), _bool(True)),
                ]
                entry = A.AssignmentNode(A.IdentifierNode(first), _bool(False))
                entered = A.IfNode(
                    A.IdentifierNode(first),
                    A.BlockNode([_statement(entry)]),
                    A.BlockNode(list(map(_statement, updates))),
                )
                test = []
                if written.condition is not None:
                    ended = A.UnaryOpNode("!", written.condition)
                    test = [A.IfNode(ended, A.BlockNode([A.BreakNode()]))]
                    written.condition = None
                body = written.body
                inner = body.statements if isinstance(body, A.BlockNode) else [body]
                written.body = A.BlockNode([entered, *test, *inner])
        return [A.BlockNode([*started, written])] if started else [written]

    def _declarations(self, node):
        if node.name in self.instance.dropped:
            return []
        place = self.instance.places[node.name]
        if node.name in self.info.arrays:
            return self._declared_array(node, place)
        values = [None] * len(place.indices)
        if node.initial_value is not None:
            values = self._pointed(node.name, node.initial_value)
        kept = self._keep_conditions(filter(None, values))
        return kept + [
            A.VariableNode(
                self.slot_names[slot],
                _int_type(),
                None if terms is None else self.integer(terms),
            )
            for ((_, slot),), terms in zip(place.indices, values)
            if slot in self.slot_names
        ]

    def _pointed(self, name, value):
        """The indices that the value ``value`` gives the pointer variable ``name``."""
        return self.lowering.defined(self.instance, name, value).indices

    def _declared_array(self, node, place):
        """An array of ``int`` for each index of the array of pointers that ``node`` declares."""
        size = self.info.arrays[node.name].size
        elements = array_elements(node.initial_value)
        if node.initial_value is not None and len(elements) != literal_int(size):
            raise _PointerFormError(node.name)
        given = [self._pointed(node.name, element) for element in elements]
        declared = []
        for position, ((_, slot),) in enumerate(place.indices):
            if slot not in self.slot_names:
                continue
            indices = [self.integer(terms[position]) for terms in given]
            declared.append(
                A.VariableNode(
                    self.slot_names[slot],
                    A.ArrayType(_int_type(), size),
                    A.ArrayLiteralNode(indices) if indices else None,
                )
            )
        return declared

    def _element_assignments(self, node):
        """The assignments that point the element ``node.target`` of an array of pointers elsewhere."""
        target = self.lowering.pointer(self.instance, node.target)
        if not is_pure(node.target.index_expr):
            raise _PointerFormError(node.target.array_expr.name)
        if node.operator in ("+=", "-="):
            index = self._term(target.indices[-1][0][1])
            step = self.integer((("+", node.value),))
            return [A.AssignmentNode(index, step, node.operator)]
        if node.operator != "=":
            raise _PointerFormError(node.target.array_expr.name)
        value = self._pointed(node.target.array_expr.name, node.value)
        return self._at_once(
            [
                (self.slot_names[element.slot], self._term(element), terms)
                for ((_, element),), terms in zip(target.indices, value)
                if element.slot in self.slot_names
            ]
        )

    def _assignments(self, node):
        if isinstance(node.target, A.ArrayAccessNode):
            return self._element_assignments(node)
        name = node.target.name
        place = self.instance.places[name]
        if place.space == NULL and is_pure(node.value):
            return []
        if node.operator in ("+=", "-="):
            index = A.IdentifierNode(self.slot_names[place.indices[-1][0][1]])
            step = self.integer((("+", node.value),))
            return [A.AssignmentNode(index, step, node.operator)]
        if node.operator != "=":
            raise _PointerFormError(name)
        value = self._pointed(name, node.value)
        return self._at_once(
            [
                (self.slot_names[slot], self._term(slot), terms)
                for ((_, slot),), terms in zip(place.indices, value)
                if slot in self.slot_names and terms != (("+", slot),)
            ]
        )

    def _at_once(self, changes):
        """The assignments ``changes``, ``(name, index, terms)``, in an order in which none reads an index that has
        changed; a block with the new values in locals where no order does."""
        kept = self._keep_conditions([terms for _, _, terms in changes])
        changes = [(name, index, self.integer(terms)) for name, index, terms in changes]
        written = []
        while changes:
            free = next(
                (
                    change
                    for change in changes
                    if not any(
                        other is not change and _names(other[2], change[0])
                        for other in changes
                    )
                ),
                None,
            )
            if free is None:
                break
            changes.remove(free)
            written.append(A.AssignmentNode(*free[1:]))
        if not changes and not kept:
            return written
        used = set(self.names) | self.info.declared
        locals_ = [
            A.VariableNode(self._unique(f"next_{name}", used), _int_type(), value)
            for name, _, value in changes
        ]
        stored = [
            _statement(A.AssignmentNode(index, A.IdentifierNode(local.name)))
            for local, (_, index, _) in zip(locals_, changes)
        ]
        if not kept:
            return [*written, A.BlockNode([*locals_, *stored])]
        return [A.BlockNode([*kept, *map(_statement, written), *locals_, *stored])]

    def _write_IdentifierNode(self, node):
        name = node.name
        if name in self.info.pointers:
            if self._is_condition(node):
                return self.points_somewhere(self.instance.places[name])
            raise _PointerFormError(name)
        if name in self.instance.places:
            return self.memory(self.instance.places[name])
        if name in self.renames:
            return A.IdentifierNode(self.renames[name])
        return None

    def _is_condition(self, node):
        """Whether the truth of ``node`` is tested: ``if (p)``, ``while (p)``, ``p ? a : b``, ``!p``, ``p && q``."""
        parent = self.info.parents.get(id(node))
        if isinstance(
            parent, (A.IfNode, A.TernaryOpNode, A.WhileNode, A.DoWhileNode, A.ForNode)
        ):
            tested = getattr(parent, "condition", None)
            if tested is None:
                tested = getattr(parent, "if_condition", None)
            return tested is node
        operator = getattr(parent, "operator", None)
        if isinstance(parent, A.UnaryOpNode):
            return operator == "!"
        return isinstance(parent, A.BinaryOpNode) and operator in ("&&", "||")

    def _write_VariableNode(self, node):
        address = self.address_variable(node)
        if address is not None:
            return address
        if node.name not in self.renames:
            return None
        written = self._copied(node)
        written.name = self.renames[node.name]
        return written

    def _accessed(self, node, pointer):
        place = self.lowering.pointer(self.instance, pointer)
        # ``*buffer`` and ``*(buffer + n)`` need an index even where the buffer keeps its own name.
        indexed = isinstance(node, A.ArrayAccessNode) and isinstance(
            pointer, A.IdentifierNode
        )
        if place is None or (indexed and not place.derived):
            return None
        if not place.derived:
            self._check_offset(place.indices[-1])
            unary = isinstance(node, A.UnaryOpNode)
            if (unary, place.space, self.lowering.target) == (True, "global", "wgsl"):
                return None  # The generator writes these as elements itself.
        accessed = self.lowering.place(self.instance, node)
        if accessed is None:
            # ``p[1]`` next to a component or member that ``p`` points at is found by its bytes.
            self.lowering.movable(self.instance, place)
            raise _PointerFormError("an index into a pointer to one value")
        if accessed.space == NULL:
            return self._null_value(node, accessed)
        # The WGSL generator refuses a write to a read-only buffer itself, and names the buffer.
        if self.lowering.target != "wgsl" and self._changes(node):
            self.refuse_read_only(accessed)
        return self.memory(accessed)

    def _changes(self, node):
        """Whether the expression ``node``, or a part of it, is assigned to, incremented or decremented."""
        part, parent = node, self.info.parents.get(id(node))
        while isinstance(
            parent, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)
        ) and not (isinstance(parent, A.ArrayAccessNode) and parent.index_expr is part):
            part, parent = parent, self.info.parents.get(id(parent))
        if isinstance(parent, A.AssignmentNode):
            return parent.target is part
        return isinstance(parent, A.UnaryOpNode) and parent.operator in ("++", "--")

    def _null_value(self, node, place):
        """What reading ``node`` through a null pointer gives: C defines no value, so zero does as well as any."""
        parent = self.info.parents.get(id(node))
        while isinstance(
            parent, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)
        ):
            parent = self.info.parents.get(id(parent))
        addressed = isinstance(parent, A.UnaryOpNode) and parent.operator == "&"
        if addressed or self._changes(node) or type_from_node(place.type) is None:
            raise _PointerFormError("a null pointer that is used for more than reading")
        shape = self.lowering.views.shape(place.type)
        return _call(spelling(shape), A.LiteralNode(0, _int_type()))

    def _check_offset(self, terms):
        """Raise for an offset into a buffer that is no integer, or a constant that points before its start."""
        total = 0
        for sign, term in terms:
            negated = isinstance(term, A.UnaryOpNode) and term.operator == "-"
            value = getattr(term.operand if negated else term, "value", None)
            place = isinstance(term, A.ASTNode) and self.lowering.place(
                self.instance, term
            )
            held = place and type_from_node(place.type)
            if isinstance(value, float) or (held and held.kind not in "iu"):
                raise _PointerFormError("an offset that is no integer")
            if total is not None and isinstance(value, int):
                total += value if (sign == "+") != negated else -value
            else:
                total = None
        if total is not None and total < 0:
            raise _PointerFormError("an offset before the buffer")

    def _write_ArrayAccessNode(self, node):
        return self._accessed(node, node.array_expr)

    def _write_MemberAccessNode(self, node):
        """``p->member`` of a pointer that is always null: only the member may have a zero, not its structure."""
        whole = node
        while isinstance(whole, (A.MemberAccessNode, A.SwizzleNode)):
            swizzle = isinstance(whole, A.SwizzleNode)
            whole = whole.vector_expr if swizzle else whole.object_expr
        pointer = getattr(whole, _POINTER_FIELDS.get(type(whole), ""), None)
        if not isinstance(pointer, A.IdentifierNode):
            return None
        place = self.lowering.pointer(self.instance, pointer)
        if place is None or place.space != NULL:
            return None
        member = self.lowering.place(self.instance, node)
        return None if member is None else self._null_value(node, member)

    def _write_PointerAccessNode(self, node):
        return self._accessed(node, node.pointer_expr)

    def _write_UnaryOpNode(self, node):
        if node.operator == "*":
            return self._accessed(node, node.operand)
        if node.operator in ("++", "--"):
            place = self.lowering.pointer(self.instance, node)
            if place is not None:
                return self._term(place.indices[-1][0][1])
        return None

    def _write_BinaryOpNode(self, node):
        if node.operator in ("&", "%"):
            return self.low_bits(node)
        if node.operator not in _COMPARISONS and node.operator != "-":
            return None
        if is_null_pointer(node.left) or is_null_pointer(node.right):
            pointer = node.right if is_null_pointer(node.left) else node.left
            place = self.lowering.pointer(self.instance, pointer)
            if place is None or node.operator not in ("==", "!="):
                return None
            found = self.points_somewhere(place)
            return found if node.operator == "!=" else A.UnaryOpNode("!", found)
        sides = [
            self.lowering.pointer(self.instance, side)
            for side in (node.left, node.right)
        ]
        if None in sides:
            return None
        if self.lowering.null_choice and node.operator != "-":
            raise _PointerFormError("a comparison of pointers that may be null")
        sides = self.lowering.with_equal_members(self.instance, *sides)
        self._refuse_buffer_comparison(node, *sides)
        if not any(side.derived for side in sides):
            return None
        if sides[0].viewed and sides[0].same_memory(sides[1]):
            return self.compared(node.operator, *sides)
        if not sides[0].same_memory(sides[1]) or len(sides[0].indices) != 1:
            raise _PointerFormError("a comparison of pointers into two memories")
        left, right = (self.integer(side.indices[0]) for side in sides)
        return A.BinaryOpNode(left, node.operator, right)

    def _refuse_buffer_comparison(self, node, left, right):
        """Refuse ``src0 == src1``: the host may bind one buffer twice, and the shader cannot tell."""
        apart = left.root != right.root and "local" not in (left.space, right.space)
        if apart and not left.members and not right.members:
            target = self.lowering.target
            if self.lowering.pass_buffers and "entry" in (left.space, right.space):
                raise _UnnamedBuffers  # The calls may pass one buffer for both.
            raise PointerReinterpretationError(
                f"{target} output cannot tell whether '{left.root}' and '{right.root}' are the same buffer: they "
                "have bindings of their own, and a shader does not see which memory is bound to them",
                target_backend=target,
                reason="buffer-identity",
                source_location=getattr(node, "source_location", None),
            )

    def _write_FunctionCallNode(self, node):
        target = self.instance.calls.get(id(node))
        self.check_arguments(node)
        if target is None:
            return self.length(node) or self.atomic(node) or self._builtin_call(node)
        callee, places = target
        arguments = []
        for index, argument in enumerate(node.arguments):
            if index in places:
                arguments.extend(self._passed(callee, index, places[index]))
            else:
                arguments.append(self.node(argument))
        written = copy.copy(node)
        written.annotations = dict(node.annotations or {})
        written.function = written.name = A.IdentifierNode(callee.name)
        written.arguments = written.args = arguments
        return written

    def _passed(self, callee, index, place):
        """The arguments that pass ``place`` to memory parameter ``index`` of ``callee``."""
        name = callee.info.parameters[index].name
        binding = callee.bindings[name]
        passed = []
        if binding.kind in ("array", "buffer"):
            passed.append(self.memory(replace(place, path=place.path[:-1])))
        elif binding.kind in ("inout", "view"):
            passed.append(self.memory(place))
        elif binding.kind == "shared" and binding.root == name:
            passed.append(self.memory(replace(place, path=())))
        for position, terms in enumerate(self.lowering.passed_indices(binding, place)):
            if not self.lowering.is_zero(Slot(callee.index, name, position)):
                passed.append(self.integer(terms))
        return passed

    def _buffer_length(self, node):
        """``buffer_dimensions(b)`` of a whole buffer, whose name stays the buffer and not its first element."""
        buffer = node.arguments[0]
        if (
            not isinstance(buffer, A.IdentifierNode)
            or buffer.name in self.info.pointers
        ):
            return None
        kept = A.IdentifierNode(buffer.name)
        if buffer.name in self.renames:
            kept.name = self.renames[buffer.name]
        binding = self.instance.bindings.get(buffer.name)
        if binding is not None and binding.root not in ("", buffer.name):
            # A parameter that stands for the buffer each call passes.
            kept.name = binding.root
        return A.FunctionCallNode(A.IdentifierNode("buffer_dimensions"), [kept])

    def _builtin_call(self, node):
        """A call of a built-in that writes through the pointers it is given: it takes the variables they point at."""
        name = str(call_name(node) or "")
        if name == "buffer_dimensions" and len(node.arguments) == 1:
            return self._buffer_length(node)
        if not (name.lower().startswith("atomic") or name in _WRITING_BUILTINS):
            return None
        places = [self.lowering.pointer(self.instance, a) for a in node.arguments]
        if any(place is not None and place.viewed for place in places):
            raise _PointerFormError(name)
        written = copy.copy(node)
        written.annotations = dict(node.annotations or {})
        written.arguments = written.args = [
            (
                self.node(argument)
                if place is None or not place.derived
                else self.memory(place)
            )
            for argument, place in zip(node.arguments, places)
        ]
        return written
