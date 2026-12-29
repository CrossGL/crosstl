"""Names of a Metal program that CrossGL reads as built-in values.

``gl_`` has no meaning in Metal, so a program may use such a name for anything. SPIRV-Cross keeps the names of the
GLSL built-ins this way::

    struct main0_out { float4 gl_Position [[position]]; };
    uint count_bits(uint4 ballot, uint gl_SubgroupSize) { ... }
    constant uint3 gl_WorkGroupSize = uint3(8, 8, 1);

CrossGL has these names from GLSL, where they are built-in values whatever is declared: a function's own parameter was
read as the value of the stage, and a member as the output that GLSL declares with a type of its own.
:func:`rename_builtin_spellings` gives each such member, variable and parameter the name without the underscore,
``glPosition``. The parameter of an entry point that carries an attribute is the built-in value, and keeps its name.
"""

from __future__ import annotations

from typing import Any

from .external_functions import iterate_nodes
from .MetalAst import (
    AssignmentNode,
    MemberAccessNode,
    VariableNode,
)

__all__ = ["rename_builtin_spellings"]

_PREFIX = "gl_"


def _is_spelled_so(name: Any) -> bool:
    return isinstance(name, str) and name.startswith(_PREFIX)


class _Names:
    """New names for those of one program, the same for each use of a name."""

    def __init__(self, taken: set[str]) -> None:
        self.taken = taken
        self.given: dict[str, str] = {}

    def __call__(self, name: str) -> str:
        if name not in self.given:
            new = "gl" + name[len(_PREFIX) :].lstrip("_")
            while new in self.taken:
                new += "_"
            self.taken.add(new)
            self.given[name] = new
        return self.given[name]


def _declared(node: Any) -> bool:
    return isinstance(node, VariableNode) and bool(node.vtype)


def _rename_variables(root: Any, names: set[str], new: _Names) -> None:
    for node in iterate_nodes(root) if names else ():
        if isinstance(node, VariableNode) and node.name in names:
            node.name = new(node.name)


def rename_builtin_spellings(ast: Any) -> None:
    """Rename what ``ast`` declares under a name that starts with ``gl_``."""
    nodes = list(iterate_nodes(ast))
    spelled = {
        name
        for node in nodes
        for field in ("name", "member")
        if _is_spelled_so(name := getattr(node, field, None))
    }
    if not spelled:
        return
    new = _Names({getattr(node, "name", None) for node in nodes} - {None})

    members = {
        member.name
        for struct in getattr(ast, "structs", None) or []
        for member in getattr(struct, "members", None) or []
        if _is_spelled_so(getattr(member, "name", None))
    }
    for struct in getattr(ast, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            if getattr(member, "name", None) in members:
                member.name = new(member.name)
    for node in nodes:
        if isinstance(node, MemberAccessNode) and node.member in members:
            node.member = new(node.member)

    globals_ = {
        variable.name
        for declaration in getattr(ast, "global_variables", None) or []
        for variable in (
            [declaration.left]
            if isinstance(declaration, AssignmentNode)
            else [declaration]
        )
        if _is_spelled_so(getattr(variable, "name", None))
    }
    _rename_variables(getattr(ast, "global_variables", None), globals_, new)
    for function in getattr(ast, "functions", None) or []:
        values = {
            parameter.name
            for parameter in function.params or []
            if parameter.attributes
        }
        own = {
            node.name
            for node in iterate_nodes([function.params, function.body])
            if _declared(node) and _is_spelled_so(node.name)
        }
        _rename_variables(
            [function.params, function.body], (own | globals_) - values, new
        )
