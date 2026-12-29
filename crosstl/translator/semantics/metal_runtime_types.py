"""Metal runtime object types that no other target declares.

MSL gives shaders types for objects of the Metal runtime:

- indirect command buffers, ``command_buffer``, ``render_command`` and ``compute_command`` (MSL 4.1 section 6.17,
  "Encoding Commands for Indirect Command Buffers"), through which a kernel encodes draw and dispatch commands;
- variable rasterization rate maps, ``rasterization_rate_map_data`` and ``rasterization_rate_map_decoder`` (MSL 4.1
  section 6.11), which map between the screen and physical coordinates of a rate map the host configures.

HLSL, GLSL and SPIR-V have no shader-side counterpart. Direct3D 12 ``ExecuteIndirect`` and Vulkan indirect draws read
argument buffers that the host binds, with the commands recorded on the host. The fragment shading rates of Direct3D
12 and Vulkan expose no coordinate mapping. The type names are CrossGL built-ins so that the Metal generator can emit
them, but the other generators would copy them verbatim. :func:`refuse_metal_runtime_types` raises
:class:`MetalRuntimeTypeUnsupportedError` for a use reachable from a stage entry (directly, or through a structure
that holds one) for every target other than Metal. A use behind a function constant is left out of the output
instead (:mod:`.switched_off_constants`). A decoder an entry point itself uses unconditionally has the identity as
its full-rate form: with no rate map bound, screen and physical coordinates are the same coordinates, so the entry's
decoder calls become their argument and its rate-map parameter goes away. A decoder a helper receives is not lowered
that way; it belongs to the guarded mechanism above, and a use the guard does not cover is refused.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declared_types import _dead_functions, _nodes, _short
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .switched_off_constants import _drop_parameters, switch_off_unsupported_constants

__all__ = [
    "METAL_RUNTIME_ENUMERATORS",
    "METAL_RUNTIME_TYPES",
    "MetalRuntimeTypeUnsupportedError",
    "metal_runtime_type_uses",
    "refuse_metal_runtime_types",
]

_COMMANDS = "its indirect commands are recorded on the host"
_RATE_MAP = "its fragment shading rates expose no mapping between screen and physical coordinates"
# Type name -> (what it is, why the other targets cannot declare it).
METAL_RUNTIME_TYPES = {
    "command_buffer": ("an indirect command buffer", _COMMANDS),
    "render_command": ("an indirect render command", _COMMANDS),
    "compute_command": ("an indirect compute command", _COMMANDS),
    "rasterization_rate_map_data": ("variable rasterization rate map data", _RATE_MAP),
    "rasterization_rate_map_decoder": (
        "a variable rasterization rate map decoder",
        _RATE_MAP,
    ),
}
# The enumerators that member functions of these types take, in the spelling CrossGL keeps for them (MSL 4.1 section
# 6.17.1). Only the Metal runtime types above have a parameter of this enumeration.
METAL_RUNTIME_ENUMERATORS = frozenset(
    f"primitive_type::{name}"
    for name in ("point", "line", "line_strip", "triangle", "triangle_strip")
)
_METAL_TARGETS = frozenset({"metal", "cgl", "crossgl"})
_RATE_MAP_TYPES = frozenset(
    {"rasterization_rate_map_data", "rasterization_rate_map_decoder"}
)
_RATE_MAP_METHODS = frozenset(
    {"map_physical_to_screen_coordinates", "map_screen_to_physical_coordinates"}
)
# The targets whose output is the program with a guarded rate map switched off.
_OFF_VARIANT_TARGETS = frozenset(
    {"directx", "hlsl", "opengl", "glsl", "vulkan", "spirv"}
)


class MetalRuntimeTypeUnsupportedError(TranslationDiagnostic):
    """A Metal runtime object type used for a target that has no shader-side counterpart."""

    def __init__(self, target, name, *, source_location=None):
        self.type_name = name
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.metal-runtime-type-{name}",)
        what, why = METAL_RUNTIME_TYPES[name]
        super().__init__(
            f"'{name}' is {what}, a Metal runtime object that shaders of this target cannot declare: {why}",
            target=target,
            code=f"{CODE_PREFIX}{target}-metal-runtime-type-unsupported",
        )


def _base_name(node):
    name = getattr(node, "name", None)
    if not isinstance(name, str):
        return None
    return _short(name.split("<", 1)[0].strip())


def _holding_structs(program):
    """The structures, the runtime type names no structure of the program takes, and the structures that hold one.

    The last maps a structure name to the Metal runtime type it holds, directly or through another structure.
    """
    structs = [node for node in _nodes(program) if isinstance(node, A.StructNode)]
    runtime_types = METAL_RUNTIME_TYPES.keys() - {struct.name for struct in structs}
    holding = {}
    changed = True
    while changed:
        changed = False
        for struct in structs:
            if struct.name in holding:
                continue
            for node in _nodes(struct):
                if not isinstance(node, (A.NamedType, A.PrimitiveType)):
                    continue
                base = _base_name(node)
                held = base if base in runtime_types else holding.get(base)
                if held is not None:
                    holding[struct.name] = held
                    changed = True
                    break
    return structs, runtime_types, holding


def metal_runtime_type_uses(program):
    """``(type name, node)`` for each use of a Metal runtime type in code a stage entry can reach."""
    structs, runtime_types, holding = _holding_structs(program)
    skip = _dead_functions(program) | {id(struct) for struct in structs}
    uses = []
    for node in _nodes(program, skip):
        if not isinstance(node, (A.NamedType, A.PrimitiveType)):
            continue
        base = _base_name(node)
        held = base if base in runtime_types else holding.get(base)
        if held is not None:
            uses.append((held, node))
    return uses


def _entry_functions(program):
    """The stage entry functions of ``program``."""
    stages = getattr(program, "stages", None) or {}
    values = stages.values() if isinstance(stages, dict) else stages
    entries = {
        id(stage.entry_point)
        for stage in values
        if getattr(stage, "entry_point", None) is not None
    }
    return [
        function
        for function in iter_functions(program)
        if id(function) in entries
        or any(
            str(getattr(attribute, "name", "")).lower() == "stage_entry"
            for attribute in getattr(function, "attributes", None) or []
        )
    ]


def _type_base(node):
    """The base type name of a declaration's type, whatever wraps it (pointer, reference, buffer)."""
    for child in _nodes(node):
        if isinstance(child, (A.NamedType, A.PrimitiveType)):
            base = _base_name(child)
            if base is not None:
                return base
    return None


def _decoder_name(node):
    """The name ``node`` declares, when it declares a rate-map decoder variable or parameter."""
    if not isinstance(node, (A.VariableNode, A.ParameterNode)):
        return None
    declared = (
        getattr(node, "var_type", None)
        or getattr(node, "vtype", None)
        or getattr(node, "param_type", None)
    )
    if declared is None or _type_base(declared) != "rasterization_rate_map_decoder":
        return None
    name = getattr(node, "name", None)
    return name if isinstance(name, str) else None


def _is_decoder_constructor(node):
    """Whether ``node`` constructs a rate-map decoder (the temporary of a direct map call)."""
    if isinstance(node, A.ConstructorNode):
        return _type_base(getattr(node, "constructor_type", None)) == (
            "rasterization_rate_map_decoder"
        )
    if not isinstance(node, A.FunctionCallNode):
        return False
    callee = getattr(node, "function", None)
    return (
        isinstance(callee, A.IdentifierNode)
        and _short(callee.name) == "rasterization_rate_map_decoder"
    )


def _map_call_argument(node, decoder_names):
    """The coordinate argument of a decoder map call, or None when ``node`` is not one."""
    if not isinstance(node, A.FunctionCallNode):
        return None
    callee = getattr(node, "function", None)
    arguments = node.arguments or []
    if len(arguments) == 1 and isinstance(callee, A.MemberAccessNode):
        if callee.member in _RATE_MAP_METHODS:
            receiver = getattr(callee, "object_expr", None) or getattr(
                callee, "object", None
            )
            if (
                isinstance(receiver, A.IdentifierNode)
                and receiver.name in decoder_names
            ) or _is_decoder_constructor(receiver):
                return arguments[0]
    # The flattened spelling, ``decoder__map_screen_to_physical_coordinates(decoder, at)``.
    if len(arguments) == 2 and isinstance(callee, A.IdentifierNode):
        if any(callee.name.endswith(method) for method in _RATE_MAP_METHODS):
            receiver, argument = arguments
            if (
                isinstance(receiver, A.IdentifierNode)
                and receiver.name in decoder_names
            ):
                return argument
    return None


def _identity_entry_decoders(program, held_type):
    """Rewrite an entry point's own decoder map calls to the identity, and drop what only they read."""
    for entry in _entry_functions(program):
        decoder_names = {
            name for node in _nodes(entry) if (name := _decoder_name(node)) is not None
        }
        if not decoder_names:
            continue

        def visit(node):
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                argument = _map_call_argument(child, decoder_names)
                if argument is not None:
                    set_child(node, field, key, argument)
                    visit(argument)
                else:
                    visit(child)

        visit(entry)
        # The decoder declarations themselves are dead once their calls are gone.
        seen_lists = set()
        for node in list(_nodes(entry)):
            for value in vars(node).values():
                if not isinstance(value, list) or id(value) in seen_lists:
                    continue
                seen_lists.add(id(value))
                value[:] = [
                    item
                    for item in value
                    if not (
                        isinstance(item, A.VariableNode)
                        and _decoder_name(item) is not None
                    )
                ]
    _drop_parameters(program, held_type)


def refuse_metal_runtime_types(program, target):
    """Raise :class:`MetalRuntimeTypeUnsupportedError` for the first reachable use, unless ``target`` is Metal."""
    target = str(target or "").lower()
    if target in _METAL_TARGETS:
        return
    uses = metal_runtime_type_uses(program)
    if uses:
        _structs, runtime_types, holding = _holding_structs(program)
        what, _why = METAL_RUNTIME_TYPES[uses[0][0]]

        def held_type(declared):
            return any(
                _base_name(node) in runtime_types or _base_name(node) in holding
                for node in _nodes(declared)
                if isinstance(node, (A.NamedType, A.PrimitiveType))
            )

        switch_off_unsupported_constants(
            program,
            target,
            held_type,
            f"it switches on {what}, which this target lacks",
        )
        uses = metal_runtime_type_uses(program)
        if (
            target in _OFF_VARIANT_TARGETS
            and uses
            and all(name in _RATE_MAP_TYPES for name, _node in uses)
        ):
            _identity_entry_decoders(program, held_type)
            uses = metal_runtime_type_uses(program)
    for name, node in uses:
        raise MetalRuntimeTypeUnsupportedError(
            target, name, source_location=getattr(node, "source_location", None)
        )
