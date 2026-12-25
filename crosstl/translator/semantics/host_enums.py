"""Enums in the buffers and arguments that a host fills, as numbers.

``struct S { Kind k; float3 v; float w; };`` holds its enum in the four bytes of an ``int``. The generators declare the
enumerators as ``int`` constants, but the ones that place the members of a buffer or constant block themselves know no
size for ``Kind``: they refused the block, or left the member out and read the ones behind it at other offsets.
:func:`place_host_enums` writes the enum's underlying type where the host's data is declared.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import iter_structs
from .warp import _entries

__all__ = ["place_host_enums"]

_TYPE_FIELDS = ("member_type", "param_type", "var_type")
# CrossGL and the targets whose output keeps the source's structures, with its enums.
_NATIVE_TARGETS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "mojo", "rust"})
_INT = A.PrimitiveType("int")


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return stages.values() if hasattr(stages, "values") else stages


def _host_declarations(program):
    """The global variables, block members and entry parameters of ``program``."""
    for owner in (program, *_stages(program)):
        for field in ("cbuffers", "local_cbuffers"):
            for block in getattr(owner, field, None) or []:
                yield from block.members or []
        for field in ("global_variables", "local_variables"):
            yield from getattr(owner, field, None) or []
    for entry in _entries(program):
        yield from entry.parameters or []


def _inner_types(kind):
    """The types in ``kind``: of an array's elements, a pointer's target and a resource's arguments."""
    pending = [kind]
    while pending:
        kind = pending.pop()
        if kind is None or isinstance(kind, str):
            continue
        yield kind
        pending += [getattr(kind, "element_type", None)]
        pending += [getattr(kind, "pointee_type", None)]
        pending += list(getattr(kind, "generic_args", None) or [])


def _placed(kind, numbers):
    """``kind`` with each enum in it as a number, changed in place where it holds other types."""
    if getattr(kind, "name", None) in numbers:
        return copy.deepcopy(numbers[kind.name])
    for field in ("element_type", "pointee_type"):
        inner = getattr(kind, field, None)
        if inner is not None:
            setattr(kind, field, _placed(inner, numbers))
    arguments = getattr(kind, "generic_args", None)
    if arguments:
        kind.generic_args = [_placed(argument, numbers) for argument in arguments]
    return kind


def place_host_enums(program, target) -> None:
    """Write the enums in the data that the host fills as numbers, for a target that lays that data out."""
    if str(target or "").lower() in _NATIVE_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    numbers, structs = {}, {}
    for struct in iter_structs(program):
        if not isinstance(struct, A.EnumNode):
            structs[struct.name] = struct
        elif not any(
            getattr(variant, "fields", None) or getattr(variant, "data", None)
            for variant in struct.variants
        ):
            numbers[struct.name] = struct.underlying_type or _INT
    if not numbers:
        return
    pending, seen = list(_host_declarations(program)), set()
    while pending:
        declaration = pending.pop()
        for field in _TYPE_FIELDS:
            kind = getattr(declaration, field, None)
            names = {getattr(inner, "name", None) for inner in _inner_types(kind)}
            for name in (names & structs.keys()) - seen:
                seen.add(name)
                pending += getattr(structs[name], "members", None) or []
            if names & numbers.keys():
                setattr(declaration, field, _placed(kind, numbers))
