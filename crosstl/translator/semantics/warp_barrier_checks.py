"""Whether every invocation reaches the barriers that stand for CUDA's warp intrinsics.

:mod:`.warp` marks the barriers of its emulation that a thread may miss, as after ``if (row >= rows) return;``.
:mod:`.barriers_in_branches` and :mod:`.exits_before_barriers` then let the threads that left run the barriers too.
:func:`check_warp_barriers` runs after them and refuses a program that still has a marked barrier outside uniform
control flow.
"""

from __future__ import annotations

from .. import ast as A
from .warp import UNPROVEN_BARRIER, WarpLegalizer

__all__ = ["check_warp_barriers"]


class _Checker(WarpLegalizer):
    is_final = True

    def is_warp_call(self, node):
        return (
            isinstance(node, A.FunctionCallNode)
            and node.get_annotation(UNPROVEN_BARRIER) is not None
        )

    def combines(self, node):
        """The votes and reductions are written out already."""
        return False

    def _refuse_inside(self, function, where):
        """The barriers of a function that is not an entry point follow the entry's that call it."""

    def collective(self, node, arguments, prelude):
        self.require_convergence(node.get_annotation(UNPROVEN_BARRIER), node)
        return node


def check_warp_barriers(program, target, entry_point=None) -> None:
    """Refuse a marked barrier of ``program`` that some invocations may miss."""
    _Checker(program, target, entry_point).run()
