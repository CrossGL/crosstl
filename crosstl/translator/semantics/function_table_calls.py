"""Calls of functions that a host puts in a table whose type does not name theirs, ``table[i](x)``.

MSL gives a ``visible_function_table`` the signature of its functions (MSL section 2.18), and CrossGL lists their types
behind the name, ``visible_function_table<vec3, Light>``. The Metal generator declares a table without them as one of
``void()`` functions, which no other call fits. The other targets refuse the type itself.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX
from ..refusals import MetalRefusal
from .scoped_walk import ScopedWalker
from .table_signatures import TABLE, table_signature

__all__ = ["FunctionTableCallError", "refuse_function_table_calls"]


class FunctionTableCallError(MetalRefusal):
    """A call of a function that the host puts in a table."""

    code = f"{CODE_PREFIX}metal-function-table-call-unsupported"
    missing_capabilities = ("metal.function-table-calls",)


def refuse_function_table_calls(program, target) -> None:
    """Raise :class:`FunctionTableCallError` for a call through a table of functions in Metal output."""
    if target == "metal" and isinstance(program, A.ShaderNode):
        _FunctionTableCalls(program).run_program()


class _FunctionTableCalls(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        callee = node.function
        if isinstance(callee, A.IdentifierNode) and "[" in callee.name:
            # The parser reads ``table[i](x)`` as a constructor and names it with its index.
            callee = A.IdentifierNode(callee.name.partition("[")[0].strip())
        while isinstance(callee, A.ArrayAccessNode):
            callee = callee.array_expr
        if callee is node.function:
            return
        table = self.scope.node_type(callee)
        if TABLE in str(table or "") and table_signature(table) is None:
            name = getattr(callee, "name", None) or getattr(callee, "member", "table")
            raise FunctionTableCallError(
                f"Metal cannot call a function of the table '{name}': its type does not state the "
                f"signature of its functions, as {TABLE}<float, vec3> does",
                span=getattr(node, "source_location", None),
            )
