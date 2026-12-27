"""Local variables that one ``case`` declares and a later one uses, declared in front of the ``switch``.

The body of a ``switch`` is one scope in C++, HLSL, GLSL and Slang, so ``case 2`` may assign and read a variable that
``case 1`` declares. The generators write each case as a block of its own, where the name is unknown.
:func:`declare_switch_locals_first` moves such a declaration in front of the ``switch`` and leaves its initializer
as an assignment, which runs only where the declaration's case runs. A name that another declaration of the function
has gets a number.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .local_bindings import local_bindings
from .rewrite import child_slots, get_child

__all__ = ["declare_switch_locals_first"]

_CONSTANT = frozenset({"const", "constexpr", "final"})


def declare_switch_locals_first(program) -> None:
    if not isinstance(program, A.ShaderNode):
        return
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if body is not None and any(
            isinstance(node, A.SwitchNode) for node in _nodes(body)
        ):
            _Function(function).run()


def _nodes(root):
    waiting = [root]
    while waiting:
        node = waiting.pop()
        yield node
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                waiting.append(child)


def _case_statements(switch):
    lists = [case.statements for case in switch.cases]
    default = switch.default_case
    if default is not None:
        lists.append(
            getattr(default, "statements", default)
            if not isinstance(default, list)
            else default
        )
    return [item for item in lists if isinstance(item, list)]


class _Function:
    def __init__(self, function):
        self.body = function.body
        self.bindings = list(local_bindings(function.body).values())
        self.parameters = {item.name for item in function.parameters or []}
        self.names = self.parameters | {
            node.name
            for node in _nodes(self.body)
            if isinstance(node, (A.IdentifierNode, A.VariableNode))
        }

    def run(self):
        for node in list(_nodes(self.body)):
            statements = getattr(node, "statements", None)
            if isinstance(statements, list):
                self.block(statements)

    def block(self, statements):
        for index in range(len(statements) - 1, -1, -1):
            if isinstance(statements[index], A.SwitchNode):
                statements[index:index] = self.hoisted(statements[index])

    def hoisted(self, switch):
        made = []
        cases = _case_statements(switch)
        for case in cases:
            for index, item in reversed(list(enumerate(case))):
                if isinstance(item, A.VariableNode) and self.used_outside(item, case):
                    made.insert(0, item)
                    case[index : index + 1] = self.moved(item)
        return made

    def used_outside(self, declaration, case):
        inside = {id(node) for statement in case for node in _nodes(statement)}
        return any(
            declared is declaration and id(identifier) not in inside
            for identifier, declared in self.bindings
        )

    def moved(self, declaration):
        """Make ``declaration`` one without a value; returns the assignment that stays in its place."""
        value, declaration.initial_value = declaration.initial_value, None
        declaration.qualifiers = [
            item for item in declaration.qualifiers if str(item) not in _CONSTANT
        ]
        declaration.is_mutable = True
        self.rename(declaration)
        if value is None:
            return []
        target = A.IdentifierNode(declaration.name)
        return [A.ExpressionStatementNode(A.AssignmentNode(target, value))]

    def rename(self, declaration):
        others = [
            node
            for node in _nodes(self.body)
            if isinstance(node, A.VariableNode)
            and node.name == declaration.name
            and node is not declaration
        ]
        if not others and declaration.name not in self.parameters:
            return
        number = 1
        while f"{declaration.name}_{number}" in self.names:
            number += 1
        name = f"{declaration.name}_{number}"
        self.names.add(name)
        for identifier, declared in self.bindings:
            if declared is declaration:
                identifier.name = identifier.identifier = name
        declaration.name = name
