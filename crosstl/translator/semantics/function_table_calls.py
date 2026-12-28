"""Calls of functions that a host puts in a table, ``table[i](x)``, which Metal output cannot write.

MSL gives a ``visible_function_table`` the signature of its functions (MSL section 2.18). CrossGL's type of the same
name has none, so the Metal generator would declare a table of ``void()`` functions, and a call indexed with a name
reads like the array constructor ``table[i](x)``. The other targets refuse the type itself.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX
from ..refusals import MetalRefusal
from .scoped_walk import ScopedWalker

__all__ = ["FunctionTableCallError", "refuse_function_table_calls"]

_TABLE = "visible_function_table"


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
        if _TABLE in str(self.scope.node_type(callee) or ""):
            name = getattr(callee, "name", None) or getattr(callee, "member", "table")
            raise FunctionTableCallError(
                f"Metal cannot call a function of the table '{name}': CrossGL's {_TABLE} does not state the "
                "signature of its functions",
                span=getattr(node, "source_location", None),
            )
