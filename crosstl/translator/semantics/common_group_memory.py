"""One declaration for the group memory that several kernels of a program declare alike.

Metal and CUDA declare the memory of a thread group in the kernel that uses it. HLSL, SPIR-V, Slang and WGSL declare
it beside the kernels, and none of them can pass a pointer to it, so each helper gets a copy of its own for every
array it is called with. A library of templates such as PyTorch's group normalisation has 170 kernels that all
declare ``threadgroup float local_sums[simdgroup_size]`` and hand it to one function, which became 170 arrays and as
many copies of that function.

A thread group runs one kernel, so kernels never see each other's group memory. :func:`share_group_memory` therefore
declares the variables that have one name and one type once, at the scope of the module.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import stage_entries
from .declaration_scopes import (
    FreshNames,
    ScopedRenamer,
    declared_names,
    read_names,
)
from .threadgroup_memory import _declaration_counts, _is_workgroup_variable

__all__ = ["common_owners", "share_group_memory"]

_OWNERS = "group_memory_owners"
_TARGETS = frozenset({"directx", "vulkan", "wgsl", "slang"})


def _own_variables(entry):
    """The group variables that ``entry`` declares in the outermost block of its body."""
    if not isinstance(entry, A.FunctionNode) or not isinstance(entry.body, A.BlockNode):
        return []
    return [
        node for node in entry.body.statements or [] if _is_workgroup_variable(node)
    ]


class _Renamer(ScopedRenamer):
    """Gives the declarations in ``names``, by id, and their uses the names there."""

    def __init__(self, names):
        super().__init__((), lambda node: id(node) in names)
        self.names = names

    def declaration(self, node, renames):
        self.fresh = lambda _name: self.names[id(node)]
        super().declaration(node, renames)


def common_owners(variable) -> tuple:
    """The names of the kernels that share the group ``variable``; none for one that no kernel declared itself."""
    return (getattr(variable, "annotations", None) or {}).get(_OWNERS, ())


def share_group_memory(program, target) -> int:
    """Declare the group variables that kernels of ``program`` have in common once; returns how many are shared."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    entries = [
        (entry, stage)
        for kind, entry, _helpers, stage in stage_entries(program)
        if kind == "compute" and stage is not None
    ]
    stages = {id(entry): stage for entry, stage in entries}
    declarations = [(entry, _own_variables(entry)) for entry, _ in entries]
    if sum(bool(own) for _, own in declarations) < 2:
        return 0
    alike = {}
    for entry, own in declarations:
        local = declared_names(entry) if own else ()
        for node in own:
            # A name in the extent has to mean the same in every kernel.
            if not read_names(node.var_type) & local:
                key = node.name, repr(node.var_type), repr(node.attributes)
                alike.setdefault(key, []).append((entry, node))
    shared = [found for found in alike.values() if len(found) > 1]
    if not shared:
        return 0
    counts, names, renamed, moved = _declaration_counts(program), None, {}, set()
    for found in shared:
        variable = found[0][1]
        name = variable.name
        if counts[name] > len(found):
            names = names or FreshNames(program)
            name = names.fresh(name)
            renamed.update((id(node), name) for _, node in found)
        moved.update(id(node) for _, node in found)
    if renamed:
        for entry, own in declarations:
            if any(id(node) in renamed for node in own):
                _Renamer(renamed).statements(entry.body.statements, {})
    for entry, own in declarations:
        if own:
            entry.body.statements = [
                node for node in entry.body.statements if id(node) not in moved
            ]
    for found in shared:
        variable = found[0][1]
        variable.annotations[_OWNERS] = tuple(entry.name for entry, _ in found)
        if target == "directx":
            # Its generator writes the memory of a stage, with a type that Direct3D has, once for all of them.
            for entry, _ in found:
                stage = stages[id(entry)]
                stage.local_variables = [*(stage.local_variables or []), variable]
        else:
            program.global_variables = [*(program.global_variables or []), variable]
    return len(shared)
