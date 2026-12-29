"""Translate a selected kernel without the other kernels of its file.

``crosstl.translate(path, entry_point="scale")`` writes one kernel, and the generators leave the others out, with the
functions that only they call. A CUDA, HIP or OpenCL file may hold a hundred kernels, and a pass that refuses one of
them, or changes the form of its pointers, should not decide about the selected one. So they leave the program before
the first pass. It also saves the work on them.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import entry_dropped_function_ids

__all__ = ["drop_unselected_kernels"]


def drop_unselected_kernels(program, entry_point) -> None:
    """Remove what the kernel ``entry_point`` does not reach from ``program``, whose entries are all functions.

    The stages of a graphics program stay together, since they share their interfaces.
    """
    if not isinstance(program, A.ShaderNode) or not entry_point or program.stages:
        return
    functions = program.functions or []
    names = [entry_point] if isinstance(entry_point, str) else list(entry_point)
    if not {name.strip() for name in names} <= {node.name for node in functions}:
        return
    dropped = entry_dropped_function_ids(program, entry_point)
    if dropped:
        program.functions = [node for node in functions if id(node) not in dropped]
