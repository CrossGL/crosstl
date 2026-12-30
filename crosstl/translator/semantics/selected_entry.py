"""Translate a selected kernel without the other kernels of its file.

``crosstl.translate(path, entry_point="scale")`` writes one kernel, and the generators leave the others out, with the
functions that only they call. A file of kernels may hold a hundred of them, and a pass that refuses one of
them, or changes the form of its pointers, should not decide about the selected one. So they leave the program before
the first pass. It also saves the work on them.
"""

from __future__ import annotations

from .. import ast as A
from ..entry_names import entry_name
from .constant_reference_layouts import mark_constant_block_conflicts
from .declared_types import entry_dropped_function_ids

__all__ = ["drop_unselected_kernels"]


def drop_unselected_kernels(program, entry_point) -> None:
    """Remove what the kernel ``entry_point`` does not reach from ``program``, whose entries are all kernels.

    The stages of a graphics program stay together, since they share their interfaces.
    """
    if not isinstance(program, A.ShaderNode) or not entry_point:
        return
    stages = program.stages or {}
    if any(kind != A.ShaderStage.COMPUTE for kind in stages):
        return
    functions = program.functions or []
    entry_point = entry_name(program, entry_point)
    names = [entry_point] if isinstance(entry_point, str) else list(entry_point)
    kernels = list(stages.values())
    entries = [node.name for node in functions]
    entries += [getattr(stage.entry_point, "name", None) for stage in kernels]
    if not {name.strip() for name in names} <= set(entries):
        return
    dropped = entry_dropped_function_ids(program, entry_point)
    if dropped:
        # The Metal generator makes members of a structure's conversions to bool, which code uses without a call.
        program.functions = [
            node
            for node in functions
            if id(node) not in dropped or "__operator_bool" in str(node.name)
        ]
        if stages:
            kept = [s for s in kernels if id(s.entry_point) not in dropped]
            if len(kept) < len(kernels):
                mark_constant_block_conflicts(kernels, dropped)
            program.stages = A.StageMap({A.ShaderStage.COMPUTE: kept})
