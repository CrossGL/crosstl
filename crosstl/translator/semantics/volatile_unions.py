"""Keep observable volatile accesses when a union would become ordinary words."""

from __future__ import annotations

from .. import ast as A
from ..codegen.union_layout import UnionLayoutCollector
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declared_types import _type_references
from .hub_types import iter_structs
from .type_aliases import resolve_program_alias_types

_NATIVE = frozenset({"", "cgl", "crossgl", "cuda", "hip", "metal", "msl"})
_SHARED = frozenset(
    {
        "storage",
        "workgroup",
        "shared",
        "threadgroup",
        "groupshared",
        "device",
        "constant",
        "uniform",
    }
)


def _storage_types(program):
    """Types that can denote shared memory, including pointers introduced by casts."""
    for node in program.walk():
        if isinstance(node, (A.PointerType, A.ReferenceType)):
            yield node
        elif isinstance(node, A.NamedType) and node.name in {
            "ptr",
            "StructuredBuffer",
            "RWStructuredBuffer",
        }:
            yield node
        elif isinstance(node, A.ArrayType) and node.size is None:
            yield node
        elif isinstance(node, A.BufferNode):
            yield node.buffer_type
        elif isinstance(node, (A.VariableNode, A.ParameterNode)):
            qualifiers = (*node.qualifiers, *node.resource_qualifiers)
            if not _SHARED.isdisjoint(str(q).lower() for q in qualifiers):
                yield getattr(node, "var_type", None) or getattr(
                    node, "param_type", None
                )


def check_volatile_union_storage(program, target):
    """A local union can still be split. A shared view needs the original access width and count."""
    if str(target or "").lower() in _NATIVE or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    volatile = {
        name: member.name
        for name, struct in structs.items()
        if UnionLayoutCollector.attribute(struct, "union_layout") is not None
        for member in struct.members or ()
        if UnionLayoutCollector.attribute(member, "volatile") is not None
    }
    if not volatile:
        return

    # Follow the type graph from the storage declaration through aliases,
    # nested records and arrays. Do not reject an unrelated private object.
    types = {**structs, **resolve_program_alias_types(program)}
    pending = []
    for root in _storage_types(program):
        if root is not None:
            pending.extend(sorted(_type_references(root, ())))
    while pending:
        name = pending.pop()
        if name in volatile:
            raise TranslationDiagnostic(
                f"volatile union member '{name}.{volatile[name]}' in shared storage requires native volatile accesses",
                target=target,
                code=f"{CODE_PREFIX}volatile-union-storage-unsupported",
            )
        kind = types.pop(name, None)
        if kind is not None:
            pending.extend(sorted(_type_references(kind, ())))
