"""Source-owned names that OpenGL software-subgroup validation must not mistake for hardware subgroup built-ins.

Software subgroups refuse a raw hardware subgroup name (``gl_Subgroup*``, ``subgroup*``), because the lowering
replaces only the collectives and built-in values it models. The prefix alone does not make a name a built-in: a
parameter, local, global or function the program declares under such a name belongs to the source. This module
resolves each identifier and call through the program's lexical scopes, so only names that no declaration in scope
owns stay subject to the refusal. A call stays a built-in call unless the program declares a function of that name;
a variable of the same spelling does not turn a call into a source call.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.scoped_walk import ScopedWalker

__all__ = ["source_owned_name_node_ids"]


def _call_name(call):
    callee = getattr(call, "function", None)
    if callee is None:
        callee = getattr(call, "name", None)
    if isinstance(callee, str):
        return callee
    name = getattr(callee, "name", None)
    return name if isinstance(name, str) else None


class _SourceNames(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.owned: set[int] = set()

    def visit(self, node):
        if isinstance(node, A.IdentifierNode):
            if isinstance(node.name, str) and self.scope.is_declared(node.name):
                self.owned.add(id(node))
        elif isinstance(node, A.FunctionCallNode):
            name = _call_name(node)
            if name is not None and name in self.scope.functions:
                self.owned.add(id(node))
                callee = getattr(node, "function", None) or getattr(node, "name", None)
                if isinstance(callee, A.IdentifierNode):
                    self.owned.add(id(callee))


def source_owned_name_node_ids(program) -> set[int]:
    """The ids of the identifier and call nodes of ``program`` that resolve to the program's own declarations."""
    if not isinstance(program, A.ShaderNode):
        return set()
    walker = _SourceNames(program)
    walker.run_program()
    return walker.owned
