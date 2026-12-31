"""Module resources at one binding, each used by entry points of its own.

A module with several entry points may declare two resources with one binding, as long as no entry point uses both.
WGSL says so in "Resource Interface of a Shader", SPIR-V allows it for the same reason, and HLSL and Slang report an
overlap of registers only within one entry point::

    RWStructuredBuffer<float> a : register(u0);
    RWStructuredBuffer<uint> b : register(u0);
    [shader("compute")] [numthreads(1, 1, 1)] void first() { a[0] = 1.5; }
    [shader("compute")] [numthreads(1, 1, 1)] void second() { b[0] = 2; }

A register is a slot of one stage in Direct3D, and a binding is one of the whole pipeline. So a vertex and a fragment
shader that share only a register keep the refusal of the targets that have bindings. Metal's argument tables belong to
one stage as well.

The targets take such pairs from kernels whose parameters CUDA, OpenCL C and Metal declare, since each parameter carries
the name of its kernel (:mod:`..codegen.entry_resources`). :func:`tie_resources_to_entries` gives the resources of a
module the same mark, where two of them have one binding and no entry point reaches both. All other resources stay
resources of the module, which every entry point may use.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.hlsl_entry_arguments import (
    ENTRY_ARGUMENT_ANNOTATION,
    SHARED_ENTRY_ARGUMENT_ANNOTATION,
    entry_argument_owners,
)
from .builtin_input_reads import stage_entries
from .hub_types import call_name
from .rewrite import iter_subtree_nodes

__all__ = ["tie_resources_to_entries"]

_FIELDS = ("global_variables", "cbuffers")
_SPACES = frozenset({"group", "set", "space"})
_SLOTS = frozenset({"binding", "register", "buffer", "texture", "sampler"})


def _argument(attribute) -> str:
    arguments = getattr(attribute, "arguments", None) or []
    value = arguments[0] if arguments else None
    return str(getattr(value, "value", getattr(value, "name", value))).lower()


def _slots(declaration) -> set:
    """The slots that the attributes of ``declaration`` name, such as ``("binding", "0", "2")`` for set 0."""
    attributes = [
        (str(getattr(attribute, "name", "")).lower(), attribute)
        for attribute in getattr(declaration, "attributes", None) or []
    ]
    space = "0"
    for name, attribute in attributes:
        if name in _SPACES:
            space = _argument(attribute)
        elif name == "register" and len(attribute.arguments or []) > 1:
            space = str(
                getattr(attribute.arguments[1], "name", attribute.arguments[1])
            ).lower()
    return {
        (name, space.removeprefix("space"), _argument(attribute))
        for name, attribute in attributes
        if name in _SLOTS
    }


def _is_atomic_counter(declaration) -> bool:
    """Whether ``declaration`` is one of OpenGL's atomic counters, whose bindings are apart from all others."""
    name = getattr(getattr(declaration, "var_type", None), "name", None)
    return str(name).lower() == "atomic_uint"


def _names(function) -> set:
    """Every name that ``function`` reads or calls."""
    names = set()
    for node in iter_subtree_nodes(function):
        if isinstance(node, A.FunctionCallNode):
            names.add(call_name(node))
        elif isinstance(node, A.IdentifierNode):
            names.add(node.name)
    return names


class _Reach:
    """The names that each entry point reaches through the functions it calls."""

    def __init__(self):
        self.read = {}

    def names(self, function):
        if id(function) not in self.read:
            self.read[id(function)] = _names(function)
        return self.read[id(function)]

    def of(self, entry, helpers):
        by_name = {}
        for helper in helpers:
            by_name.setdefault(helper.name, []).append(helper)
        found, pending, seen = set(), [entry], {id(entry)}
        while pending:
            names = self.names(pending.pop())
            for name in names - found:
                for helper in by_name.get(name, ()):
                    if id(helper) not in seen:
                        seen.add(id(helper))
                        pending.append(helper)
            found |= names
        return found


def _pairs(declarations):
    """The pairs of ``declarations`` that name one slot, and the slots that they share."""
    slots = [_slots(declaration) for declaration in declarations]
    for index, declaration in enumerate(declarations):
        for other in range(index):
            shared = slots[index] & slots[other]
            if shared:
                yield declarations[other], declaration, shared


def _declared(declaration) -> set:
    """The names that the module gets from ``declaration``: its own one, and those of a block's members."""
    members = getattr(declaration, "members", None) or []
    return {declaration.name, *(getattr(member, "name", None) for member in members)}


def _block_type(declaration):
    """The name of the structure of a GLSL storage block, or ``None`` for any other resource."""
    if any(
        str(getattr(attribute, "name", "")).lower() == "glsl_buffer_block"
        for attribute in getattr(declaration, "attributes", None) or []
    ):
        return getattr(getattr(declaration, "var_type", None), "name", None)
    return None


def _drop_unread(program, declarations, reach) -> list:
    """The :func:`_pairs` of ``declarations``, without those that nothing in ``program`` reads.

    A resource that nothing reads is not part of any entry point's interface, so it leaves the program when it shares a
    slot, as the resources of the other entry points do in the translation of a selected one.
    """
    pairs = list(_pairs(declarations))
    if not pairs:
        return []
    read = set()
    for field in ("functions", "global_variables", "constants"):
        for node in getattr(program, field, None) or []:
            read |= reach.names(node)
    for stage in (getattr(program, "stages", None) or {}).values():
        read |= reach.names(stage)
    dropped = set()
    for first, second, _shared in pairs:
        if id(first) not in dropped and id(second) not in dropped:
            # Of two that nothing reads, the first one stays.
            unread = [node for node in (first, second) if not _declared(node) & read]
            dropped.update(id(node) for node in unread[-1:])
    blocks = {
        _block_type(node) for pair in pairs for node in pair[:2] if id(node) in dropped
    }
    # A GLSL storage block's structure declares nothing else, and no other declaration can hold its unsized array.
    dropped.update(
        id(struct)
        for struct in getattr(program, "structs", None) or []
        if struct.name in blocks
    )
    for field in (*_FIELDS, "structs"):
        nodes = getattr(program, field, None) or []
        if any(id(node) in dropped for node in nodes):
            setattr(program, field, [node for node in nodes if id(node) not in dropped])
    return [pair for pair in pairs if not {id(pair[0]), id(pair[1])} & dropped]


def _binds_parameters(entries) -> bool:
    """Whether an entry point of the graphics pipeline takes a resource as a parameter."""
    return any(
        _slots(parameter)
        for kind, entry, _helpers, _stage in entries
        if kind != "compute"
        for parameter in getattr(entry, "parameters", None) or []
    )


def _apart(first, second, shared, target) -> bool:
    """Whether no pipeline binds two resources in the slots ``shared``: ``first`` and ``second`` are their users."""
    if {name for _, name in first} & {name for _, name in second}:
        return False
    if target == "metal" or any(kind != "register" for kind, *_ in shared):
        return True
    return all(
        kind == other or "compute" in (kind, other)
        for kind, _ in first
        for other, _ in second
    )


def tie_resources_to_entries(program, target) -> None:
    """Mark the resources of ``program`` that share a binding with the entry points that use them."""
    if not isinstance(program, A.ShaderNode):
        return
    entries = list(stage_entries(program))
    declarations = [
        declaration
        for field in _FIELDS
        for declaration in getattr(program, field, None) or []
        if entries
        and not entry_argument_owners(declaration)
        and not _is_atomic_counter(declaration)
    ]
    reach = _Reach()
    pairs = _drop_unread(program, declarations, reach)
    names = [entry.name for _, entry, _, _ in entries]
    if not pairs or len(set(names)) < len(names) or _binds_parameters(entries):
        return
    reached = [
        ((kind, entry.name), reach.of(entry, helpers))
        for kind, entry, helpers, _ in entries
    ]
    nodes = {id(node): node for *pair, _shared in pairs for node in pair}
    users = {
        key: [user for user, found in reached if _declared(node) & found]
        for key, node in nodes.items()
    }
    together = {
        id(node)
        for *pair, shared in pairs
        if not _apart(users[id(pair[0])], users[id(pair[1])], shared, target)
        for node in pair
    }
    for key, node in nodes.items():
        owners = tuple(name for _, name in users[key])
        if key in together or not owners:
            continue
        if len(owners) == 1:
            node.add_annotation(ENTRY_ARGUMENT_ANNOTATION, owners[0])
        else:
            node.add_annotation(SHARED_ENTRY_ARGUMENT_ANNOTATION, owners)
