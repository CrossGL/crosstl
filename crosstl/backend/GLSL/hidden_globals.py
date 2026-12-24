"""Locals and parameters that hide a global the importer writes as a member.

GLSL lets a function declare a parameter or local named after a global, which it then hides until the end of its scope
(GLSL 4.60 section 4.2.2). The importer writes some globals as members: the inputs of a vertex or fragment shader and
the outputs of a vertex shader (``input.uv``), and the members of a buffer block without an instance name. It finds
them by name, so ``vec4 tint(vec2 uv) { return vec4(uv, 0, 1); }`` read the shader's ``uv`` instead of the argument.
:func:`rename_hidden_globals` gives such a parameter or local a name of its own, in its scope alone: the same function
may use the global before the local is declared, in the local's own initializer, and after its block.
"""

from __future__ import annotations

from .block_member_names import function_variable_names
from .OpenglAst import (
    ForNode,
    MemberAccessNode,
    SwitchNode,
    VariableNode,
)

__all__ = ["rename_hidden_globals"]

# The fields that hold the statements of a scope: of a block, a loop, a branch and a case.
_SCOPES = frozenset({"statements", "body", "if_body", "else_body"})


class _Renamer:
    def __init__(self, names, taken):
        self.names = names
        self.taken = taken
        self.scopes = []
        self.seen = set()
        self.count = 0

    def run(self, function):
        self.scopes = [{}]
        self.visit(getattr(function, "params", None))
        # A function's parameters and its outermost locals share one scope.
        self.visit(getattr(function, "body", None))

    def scoped(self, value):
        self.scopes.append({})
        self.visit(value)
        self.scopes.pop()

    def visit(self, value):
        if isinstance(value, (list, tuple)):
            for item in value:
                self.visit(item)
            return
        if not hasattr(value, "__dict__") or id(value) in self.seen:
            return
        self.seen.add(id(value))
        if isinstance(value, VariableNode):
            self.variable(value)
        elif isinstance(value, SwitchNode):
            self.switch(value)
        elif isinstance(value, ForNode):
            self.scopes.append({})
            self.fields(value)
            self.scopes.pop()
        else:
            self.fields(value)

    def fields(self, node, skipped=()):
        for field, child in list(vars(node).items()):
            if field == "parent" or field in skipped:
                continue
            if isinstance(node, MemberAccessNode) and field == "member":
                continue
            if field in _SCOPES:
                self.scoped(child)
            elif field == "else_if_chain":
                for condition, body in child or ():
                    self.visit(condition)
                    self.scoped(body)
            else:
                self.visit(child)

    def variable(self, node):
        # The scope of a declared name starts after its own initializer.
        self.fields(node)
        if not isinstance(node.name, str):
            return
        name, bracket, rest = node.name.partition("[")
        if getattr(node, "vtype", None):
            if name not in self.names:
                return
            self.scopes[-1][name] = self.fresh(name)
        for scope in reversed(self.scopes):
            if name in scope:
                node.name = scope[name] + bracket + rest
                return

    def switch(self, node):
        # Every case of a switch is in one scope, in the order the source has them.
        self.visit(node.expression)
        cases = [(case.value, case.body) for case in node.cases or []]
        if node.default_case is not None:
            position = getattr(node, "default_index", None)
            position = len(cases) if position is None else position
            cases.insert(position, (None, node.default_case))
        self.scopes.append({})
        for value, body in cases:
            self.visit(value)
            self.visit(body)
        self.scopes.pop()

    def fresh(self, name):
        index = 1
        while f"{name}_{index}" in self.taken:
            index += 1
        fresh = f"{name}_{index}"
        self.taken.add(fresh)
        self.count += 1
        return fresh


def _global_names(shader):
    """The names that ``shader`` declares outside its functions."""
    for field, declarations in vars(shader).items():
        if field == "parent" or not isinstance(declarations, (list, tuple)):
            continue
        for declaration in declarations:
            for node in (declaration, *(getattr(declaration, "members", None) or [])):
                name = getattr(node, "name", None)
                if isinstance(name, str):
                    yield name.split("[", 1)[0]


def rename_hidden_globals(shader, names) -> int:
    """Rename the parameters and locals of ``shader`` that hide a global of ``names``; returns how many."""
    names = frozenset(name for name in names if isinstance(name, str))
    if not names:
        return 0
    taken = function_variable_names(shader) | set(names) | set(_global_names(shader))
    renamer = _Renamer(names, taken)
    for function in getattr(shader, "functions", None) or []:
        renamer.run(function)
    return renamer.count
