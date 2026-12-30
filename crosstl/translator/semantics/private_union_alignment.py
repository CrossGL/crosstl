"""Unions that only variables of the program hold, declared with the alignment of their words.

``union Vec { float f[4]; struct { float x, y, z, w; } s; }`` takes 16 bytes and has the alignment of a ``float``. The
targets without unions store it as one ``uvec4``, whose alignment is 16, and refused it: a structure around it in a
buffer would have its other members in other places. Once the buffers that hold such a union are words
(:mod:`.structured_layouts`), no host sees the places of a union, and :func:`align_private_unions` says so in
``@union_layout``.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.union_layout import WORD_STORAGE_SIZES, union_alignment, union_size
from .buffer_array_pointers import is_buffer_type
from .declared_types import _type_references
from .hub_types import iter_functions
from .rewrite import clone
from .scoped_walk import parameter_type

__all__ = ["align_private_unions"]

# The targets that declare unions themselves.
_KEEP = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "msl", "opencl"})
_PRIVATE = frozenset(
    {"const", "groupshared", "private", "shared", "static", "threadgroup", "workgroup"}
)


def _is_visible(declaration, declared):
    """Whether the host, or another stage, places the values of ``declaration``."""
    if isinstance(declared, (A.PointerType, A.ReferenceType)) or is_buffer_type(
        declared
    ):
        return getattr(declared, "address_space", None) not in (
            "thread",
            "function",
            *_PRIVATE,
        )
    names = {str(name).lower() for name in declaration.qualifiers or []}
    return names.isdisjoint(_PRIVATE)


def _has_weak_alignment(node):
    """Whether ``node`` is a union of whole words whose size is a larger multiple of its alignment."""
    size = union_size(node)
    if size not in WORD_STORAGE_SIZES:
        return False
    alignment = union_alignment(node)
    return alignment < size and not size % alignment


def align_private_unions(program, target) -> int:
    """Give the unions of ``program`` that no host sees their size as alignment; returns how many there were."""
    if str(target or "").lower() in _KEEP or not isinstance(program, A.ShaderNode):
        return 0
    structs = {
        node.name: node
        for node in program.structs or []
        if isinstance(node, A.StructNode)
    }
    found = {name: node for name, node in structs.items() if _has_weak_alignment(node)}
    if not found:
        return 0
    visible = [*(program.cbuffers or [])]
    for owner in (program, *(program.stages or {}).values()):
        visible.extend(getattr(owner, "local_cbuffers", None) or [])
        for field in ("global_variables", "local_variables"):
            visible.extend(
                variable
                for variable in getattr(owner, field, None) or []
                if _is_visible(variable, variable.var_type)
            )
    entries = {id(stage.entry_point) for stage in (program.stages or {}).values()}
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            declared = parameter_type(parameter)
            if id(function) in entries or is_buffer_type(declared):
                visible.append(parameter)
        if id(function) in entries:
            visible.append(function.return_type)
    pending = set()
    for node in visible:
        if node is not None:
            pending |= _type_references(node, frozenset())
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in structs:
            continue
        seen.add(name)
        pending |= _type_references(structs[name], frozenset())
    changed = 0
    for name, node in found.items():
        if name in seen:
            continue
        arguments = next(
            attribute.arguments
            for attribute in node.attributes
            if str(attribute.name).lower() == "union_layout"
        )
        arguments[1] = clone(arguments[0])
        changed += 1
    return changed
