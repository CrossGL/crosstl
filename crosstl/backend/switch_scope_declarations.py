"""Declarations that several cases of a C switch share.

The body of a C, C++, HLSL or GLSL ``switch`` is one block: a ``case`` label opens no scope of its own (C++17
[stmt.switch], [basic.scope.block]). A variable declared under one label is therefore in scope under the labels that
follow, and hides an outer variable of the same name there::

    switch (values[1]) {
        case 0:
            uint values[2];
            values[0] = 9;      // the local array
            break;
        case 3:
            values[0] = 11;     // still the local array, not the buffer
    }

Every clause of a CrossGL switch is a scope of its own, so the second case would name the buffer, or nothing at all.
:func:`share_switch_declarations` runs on a parsed unit before it is converted. It moves a declaration that a later
clause refers to in front of its switch, where all clauses see it. When the name also means something else in the
function, the moved variable gets a new name. An initializer stays in the clause as an assignment, because only the
label it stands under runs it. A switch that shares nothing between its clauses is left as it is.
"""

from __future__ import annotations

import copy

from .switch_clauses import ordered_switch_clauses, switch_default_statements

__all__ = ["share_switch_declarations"]

_SKIPPED_FIELDS = frozenset({"parent", "source_location", "annotations"})
# Fields whose text is no expression. Some parsers keep a lone identifier as its text instead of a VariableNode.
_TEXT_FIELDS = frozenset(
    {
        "attributes",
        "capture",
        "member",
        "method",
        "name",
        "namespace",
        "op",
        "operator",
        "qualifiers",
        "return_type",
        "semantic",
        "target_type",
        "template_args",
        "type_name",
        "vtype",
    }
)
_PLAIN_TYPES = frozenset({str, int, float, bool})
_FUNCTION_KINDS = frozenset({"FunctionNode", "KernelNode", "ConstructorNode"})
_CONSTANT_QUALIFIERS = frozenset({"const", "constexpr", "static"})


class _Slot:
    """Where a node, list or tuple holds a value, so that the value can be replaced."""

    def __init__(self, holder, key):
        self.holder = holder
        self.key = key

    def get(self):
        if isinstance(self.holder, _Slot):
            return self.holder.get()[self.key]
        if isinstance(self.holder, list):
            return self.holder[self.key]
        return getattr(self.holder, self.key)

    def set(self, value) -> None:
        if isinstance(self.holder, _Slot):
            items = list(self.holder.get())
            items[self.key] = value
            self.holder.set(tuple(items))
        elif isinstance(self.holder, list):
            self.holder[self.key] = value
        else:
            setattr(self.holder, self.key, value)


def _is_node(value) -> bool:
    return hasattr(value, "__dict__") and not isinstance(value, type)


def _slots(value, slot=None) -> list[_Slot]:
    """The slots of the values ``value`` holds; ``body`` and ``statements`` of a case are one list and count once."""
    if isinstance(value, list):
        return [_Slot(value, index) for index in range(len(value))]
    if isinstance(value, tuple):
        return [_Slot(slot, index) for index in range(len(value))] if slot else []
    if not _is_node(value):
        return []
    slots = []
    seen = set()
    for name, held in vars(value).items():
        if name in _SKIPPED_FIELDS or (isinstance(held, str) and name in _TEXT_FIELDS):
            continue
        if isinstance(held, (list, tuple)) or _is_node(held):
            if name in _TEXT_FIELDS or id(held) in seen:
                continue
            seen.add(id(held))
        slots.append(_Slot(value, name))
    return slots


def _walk(root):
    """Every value under ``root``, each node and list once."""
    seen = set()
    stack = [(root, None)]
    while stack:
        value, slot = stack.pop()
        if isinstance(value, (list, tuple)) or _is_node(value):
            if id(value) in seen:
                continue
            seen.add(id(value))
        yield value
        stack.extend((inner.get(), inner) for inner in reversed(_slots(value, slot)))


def _kind(node) -> str:
    return type(node).__name__


def _is_declaration(node) -> bool:
    return _kind(node) == "VariableNode" and bool(getattr(node, "vtype", None))


def _names(root) -> list[str]:
    """Every name a node under ``root`` carries and every lone identifier in it, with repetitions."""
    names = []
    for value in _walk(root):
        name = value if isinstance(value, str) else getattr(value, "name", None)
        if isinstance(name, str):
            names.append(name)
    return names


def _declared_variable(statement):
    """The variable ``statement`` declares when its declaration can be moved, else None."""
    declaration = statement
    if _kind(statement) == "AssignmentNode":
        declaration = statement.left
        if getattr(statement, "operator", "=") != "=" or (
            _kind(statement.right) == "InitializerListNode"
        ):
            return None
    if not _is_declaration(declaration) or not isinstance(declaration.name, str):
        return None
    if getattr(declaration, "value", None) is not None:
        return None
    if getattr(declaration, "is_const", False) or _CONSTANT_QUALIFIERS & {
        str(qualifier) for qualifier in getattr(declaration, "qualifiers", None) or []
    }:
        return None
    return declaration


class _References:
    """The slots that refer to the variable ``name`` in a sequence of statements that lies in its scope."""

    def __init__(self, name: str):
        self.name = name
        self.found: list[_Slot] = []
        self.seen: set[int] = set()

    def visit_statements(self, slots) -> bool:
        """Visit one block; True when the block declares ``name`` again, which hides the variable after it."""
        return any(self.visit(slot) for slot in slots)

    def visit(self, slot) -> bool:
        node = slot.get()
        if isinstance(node, (list, tuple)):
            self.visit_statements(_slots(node, slot))
            return False
        if isinstance(node, str):
            if node == self.name:
                self.found.append(slot)
            return False
        if not _is_node(node) or id(node) in self.seen:
            return False
        self.seen.add(id(node))
        kind = _kind(node)
        if kind == "VariableNode" and node.name == self.name:
            if _is_declaration(node):
                # A declarator is in scope in its own initializer and extents, so nothing in them names the variable.
                return True
            self.found.append(_Slot(node, "name"))
        if kind == "AssignmentNode" and _is_declaration(node.left):
            hides = self.visit(_Slot(node, "left"))
            if not hides:
                self.visit(_Slot(node, "right"))
            return hides
        if kind == "SwitchNode":
            self.visit(_Slot(node, "expression"))
            self.visit_clauses(_clause_lists(node))
            return False
        if kind == "LambdaNode" or kind == "ForNode":
            head = _Slot(node, "params" if kind == "LambdaNode" else "init")
            value = head.get()
            slots = _slots(value, head) if isinstance(value, (list, tuple)) else [head]
            if self.visit_statements(slots):
                return False
        if kind == "RangeForNode":
            self.visit(_Slot(node, "iterable"))
            if node.name == self.name:
                return False
        self.visit_children(node)
        return False

    def visit_children(self, node) -> None:
        for slot in _slots(node):
            self.visit(slot)

    def visit_clauses(self, clauses) -> None:
        for statements in clauses:
            if self.visit_statements(_slots(statements)):
                return


def _fresh_name(name: str, taken: set[str]) -> str:
    index = 1
    while f"{name}_{index}" in taken:
        index += 1
    return f"{name}_{index}"


def _references_after(clauses, clause_index: int, position: int, name: str):
    """``(own, later)``: the references in the rest of the declaring clause and those in the clauses after it."""
    references = _References(name)
    statements = clauses[clause_index]
    hidden = references.visit_statements(_slots(statements)[position + 1 :])
    own = list(references.found)
    references.found = []
    if not hidden:
        references.visit_clauses(clauses[clause_index + 1 :])
    return own, references.found


def _clause_lists(switch) -> list[list]:
    """The statement lists of the clauses of ``switch`` in source order, as the parser stored them."""
    default = switch_default_statements(switch)
    stored = {id(None): default}
    for case in switch.cases or []:
        stored[id(case.value)] = case.statements
    lists = []
    for value, _ in ordered_switch_clauses(switch):
        statements = stored.get(id(value))
        if not isinstance(statements, list):
            return []
        lists.append(statements)
    return lists


def _shared_declarations(function, switch, taken: set[str]) -> list:
    """Take the declarations later clauses of ``switch`` refer to out of their clauses and return them in order."""
    clauses = _clause_lists(switch)
    moved = []
    for clause_index, statements in enumerate(clauses[:-1]):
        position = 0
        while position < len(statements):
            statement = statements[position]
            declaration = _declared_variable(statement)
            if declaration is None:
                position += 1
                continue
            own, later = _references_after(
                clauses, clause_index, position, declaration.name
            )
            if not later:
                position += 1
                continue
            references = own + later
            outer = copy.copy(declaration)
            if _names(function).count(declaration.name) > len(references) + 1:
                outer.name = _fresh_name(declaration.name, taken)
                taken.add(outer.name)
                for reference in references:
                    reference.set(outer.name)
            moved.append(outer)
            if statement is declaration:
                del statements[position]
                continue
            statement.left = type(declaration)("", outer.name)
            position += 1
    return moved


def _nodes(root):
    """Every node under ``root``, once and in order: this walk needs no slots, and is far cheaper than :func:`_walk`."""
    seen = set()
    stack = [root]
    while stack:
        value = stack.pop()
        if value is None or value.__class__ in _PLAIN_TYPES or id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, (list, tuple)):
            stack.extend(reversed(value))
        elif _is_node(value):
            yield value
            stack.extend(reversed(vars(value).values()))


def _may_share(root) -> bool:
    """A declaration can reach a later label only from a non-final clause.

    Use the same source order and declaration rules as the move itself. A switch
    with only assignments need not trigger a full name and reference walk.
    """
    return any(
        _declared_variable(statement) is not None
        for node in _nodes(root)
        if _kind(node) == "SwitchNode"
        for clause in _clause_lists(node)[:-1]
        for statement in clause
    )


def share_switch_declarations(ast) -> None:
    """Move each declaration that later clauses of its switch refer to in front of the switch."""
    if not _may_share(ast):
        return
    functions = [
        node
        for node in _nodes(ast)
        if _kind(node) in _FUNCTION_KINDS and _may_share(node)
    ]
    if not functions:
        return
    taken = set(_names(ast))
    for function in functions:
        for block in [node for node in _walk(function) if isinstance(node, list)]:
            position = 0
            while position < len(block):
                if _kind(block[position]) == "SwitchNode":
                    moved = _shared_declarations(function, block[position], taken)
                    block[position:position] = moved
                    position += len(moved)
                position += 1
