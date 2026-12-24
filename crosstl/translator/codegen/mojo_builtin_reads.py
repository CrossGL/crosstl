"""CrossGL built-in values that Mojo output reads by name: lowered to a ``max.gpu`` value, or refused.

A Mojo kernel's built-in inputs are the values ``max.gpu`` defines: ``thread_idx``, ``block_idx``, ``block_dim``,
``grid_dim``, ``global_idx``, ``lane_id()``, ``sm_id()`` and ``WARP_SIZE``. The generator writes each CrossGL
built-in it reads with those (:data:`~.mojo_tables.MOJO_GPU_BUILTIN_ALIASES` and
:data:`~.mojo_tables.MOJO_BUILTIN_PLACEHOLDERS`). A ``gl_`` built-in that none of them computes, such as
``gl_WarpIDNV``, ``gl_VertexIndex`` or ``gl_RayTmaxEXT``, used to be copied into the output by name, where Mojo
reads an undeclared value; :func:`refuse_mojo_unmapped_builtin` refuses it by name instead.
"""

from __future__ import annotations

from ..refusals import MojoRefusal
from ..semantics.builtin_names import is_crossgl_gl_builtin

__all__ = ["refuse_mojo_unmapped_builtin"]


def refuse_mojo_unmapped_builtin(name, declared_names):
    """Refuse a read of the CrossGL built-in ``name`` that no Mojo kernel value computes.

    ``declared_names`` holds the program's own variables and parameters, which a read of that name means instead.
    """
    if name in declared_names or not is_crossgl_gl_builtin(name):
        return
    raise MojoRefusal(
        f"the CrossGL built-in {name} has no Mojo spelling: no max.gpu value a Mojo kernel reads computes it"
    )
