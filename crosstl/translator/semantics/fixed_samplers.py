"""Fixed sampler state on targets whose host fixes it: a bound sampler plus a ``crosstl-fixed-samplers`` record.

MSL declares sampler state in shader source (``constexpr sampler s(filter::linear)``, MSL 3.2 section 2.10) and
CrossGL keeps it as a ``sampler(...)`` constructor (:mod:`.sampler_states`). Direct3D and Vulkan fix sampler state
outside the shader instead, in objects the shader only names through a binding:

* Direct3D 12 through a static sampler of the root signature (``D3D12_STATIC_SAMPLER_DESC``) or a sampler
  descriptor, and Direct3D 11 through a sampler state object (``ID3D11Device::CreateSamplerState``), both bound to
  the shader's ``SamplerState`` register;
* Vulkan through an immutable sampler of the descriptor set layout (``VkDescriptorSetLayoutBinding::
  pImmutableSamplers``) or a sampler descriptor at the shader's ``sampler`` binding;
* OpenGL through a sampler object bound to the texture unit of each combined uniform the sampler is read through
  (OpenGL 4.6 section 8.2), since GLSL combines every texture with the sampler state it is read through. WebGL 2
  has the same sampler objects (``gl.createSampler``);
* WebGPU through a sampler of the bind group (``GPUDevice.createSampler``), at the shader's ``@group`` and
  ``@binding``; Slang through the object of the API its output is compiled for.

:func:`bind_fixed_samplers` turns every fixed sampler of a program into a sampler resource the host binds, so the
shader samples exactly as it would through a bound sampler, and records each one's state in
``program.annotations["fixed_samplers"]``. The generators write those records, with the register or binding they
gave each sampler (for GLSL, the combined uniforms and texture units it reaches), in a ``// crosstl-fixed-samplers:``
artifact header (HLSL, GLSL, Slang, WGSL) or an ``OpSourceExtension "crosstl-fixed-samplers: ..."`` debug instruction (SPIR-V);
the host creates the sampler from it. The state keeps the CrossGL (MSL) vocabulary of
:class:`.sampler_states.SamplerState`. The host maps it as follows:

* ``clamp_to_zero`` addressing is border addressing with a transparent black border, which WebGL 2 and WebGPU do not have, so
  a sampler with either is refused there unless its reads become texel fetches (:mod:`.fixed_sampler_reads`);
* ``mip_filter::none`` is point mip filtering with the maximum LOD at 0 (Direct3D) or 0.25 (Vulkan section 13.1.1);
* ``max_anisotropy(n)`` above 1 selects anisotropic filtering with that maximum;
* ``lod_clamp(min, max)`` sets the minimum and maximum LOD;
* ``compare_func`` is the comparison function of a comparison sampler.

Each fixed sampler becomes one module-scope sampler. A sampler declared at module scope keeps its declaration; a
local one moves to module scope, and an inline ``sampler(...)`` operand becomes a reference to a new one. Each takes
the next sampler slot after every slot the program already names, so no existing binding moves, and keeps its name
unless another declaration uses it. Pixel (unnormalized) coordinates are refused: Direct3D samplers have none, and
Vulkan restricts unnormalized samplers to single-level images sampled without LOD, offsets or comparison, which this
pass does not check.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from .. import ast as A
from ..artifact_contracts import FIXED_SAMPLER_PREFIX
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .sampler_states import (
    FixedSamplerStateUnsupportedError,
    SamplerState,
    decode_sampler_state,
    is_sampler_constructor,
)

__all__ = [
    "ANNOTATION",
    "BINDING_TARGETS",
    "BORDERLESS_TARGETS",
    "FixedSamplerCoordinatesUnsupportedError",
    "addresses_border",
    "bind_fixed_samplers",
    "fixed_declaration_state",
    "fixed_sampler_header",
    "is_sampler_type",
    "ordered_nodes",
]

ANNOTATION = "fixed_samplers"
FIXED_SAMPLER_SCHEMA_VERSION = 1
# Every spelling of a target whose host binds the sampler state.
BINDING_TARGETS = frozenset(
    {
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "vulkan",
        "spirv",
        "opengl",
        "glsl",
        "wgsl",
        "slang",
    }
)
_WEBGL = "webgl"
# The targets whose hosts have no border addressing, with the reason.
BORDERLESS_TARGETS = {
    _WEBGL: (
        "OpenGL ES 3.0 samplers address no border, so WebGL 2 has no clamp_to_zero or clamp_to_border"
    ),
    "wgsl": (
        "WebGPU samplers address no border (GPUAddressMode), so WGSL has no clamp_to_zero or clamp_to_border"
    ),
}
# The generators that give a sampler without an attribute the next free binding.
_SELF_BINDING_TARGETS = frozenset({"wgsl"})
_BORDER_ADDRESSES = frozenset({"clamp_to_zero", "clamp_to_border"})
_FIXED_QUALIFIERS = frozenset({"const", "constexpr"})
_DROPPED_QUALIFIERS = _FIXED_QUALIFIERS | {"static"}
_INLINE_NAME = "crosstl_fixed_sampler"
_VULKAN_TARGETS = frozenset({"vulkan", "spirv"})
_SET_ATTRIBUTES = frozenset({"set", "group", "space"})


def addresses_border(state):
    """Whether ``state`` reads a border colour outside the texture."""
    return bool(_BORDER_ADDRESSES & {state.s_address, state.t_address, state.r_address})


class FixedSamplerCoordinatesUnsupportedError(TranslationDiagnostic):
    """A fixed sampler with pixel coordinates on a target whose host samplers cannot carry them."""

    def __init__(self, target, name):
        self.missing_capabilities = (f"{target}.unnormalized-sampler-coordinates",)
        super().__init__(
            f"fixed sampler {name} uses pixel coordinates (coord::pixel), which {target} cannot bind: Direct3D "
            "samplers have no unnormalized coordinates, and Vulkan allows them only for single-level images "
            "sampled without LOD, offsets or comparison",
            target=target,
            code=f"{CODE_PREFIX}{target}-unnormalized-sampler-coordinates-unsupported",
        )


def is_sampler_type(var_type) -> bool:
    return getattr(var_type, "name", None) == "sampler" or str(var_type) == "sampler"


def fixed_declaration_state(node):
    """The state a fixed sampler declaration fixes, or ``None`` for any other node."""
    if not isinstance(node, A.VariableNode) or not is_sampler_type(
        getattr(node, "var_type", None)
    ):
        return None
    initial = getattr(node, "initial_value", None)
    if initial is not None:
        return (
            decode_sampler_state(initial) if is_sampler_constructor(initial) else None
        )
    qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", None) or []}
    return SamplerState() if qualifiers & _FIXED_QUALIFIERS else None


# A slot of the walk below whose child is read when the walk reaches it.
_UNREAD = object()


def ordered_nodes(node, owner=None, field=None, key=None):
    """``(node, owner, field, key)`` for every node under ``node`` in source order.

    The walk keeps the slots still to visit on a stack and reads each when it reaches it, as a recursive walk does;
    a recursive generator would pass every node through one frame per level of nesting.
    """
    pending = [(node, owner, field, key)]
    pop = pending.pop
    extend = pending.extend
    node_type = A.ASTNode
    while pending:
        node, owner, field, key = pop()
        if node is _UNREAD:
            node = get_child(owner, field, key)
        if isinstance(node, list):
            items = [(item, owner, field, index) for index, item in enumerate(node)]
            items.reverse()
            extend(items)
            continue
        if not isinstance(node, node_type):
            continue
        yield node, owner, field, key
        slots = child_slot_list(node)
        if slots:
            children = [
                (_UNREAD, node, slot_field, slot_key) for slot_field, slot_key in slots
            ]
            children.reverse()
            extend(children)


def _declared_names(program):
    counts = {}

    def count(name):
        if name:
            counts[name] = counts.get(name, 0) + 1

    for node, *_ in ordered_nodes(program):
        if isinstance(node, (A.VariableNode, A.FunctionNode, A.StructNode)):
            count(getattr(node, "name", None))
        for parameter in getattr(node, "parameters", None) or []:
            count(getattr(parameter, "name", None))
    return counts


def _slot_number(attribute):
    name = str(getattr(attribute, "name", "")).lower()
    arguments = getattr(attribute, "arguments", None) or []
    if not arguments:
        return None
    value = getattr(arguments[0], "value", getattr(arguments[0], "name", arguments[0]))
    text = str(value).strip()
    if name == "sampler" and text.isdigit():
        return int(text)
    if name == "register" and text[:1].lower() == "s" and text[1:].isdigit():
        return int(text[1:])
    return None


def _attributes(program):
    for node, *_ in ordered_nodes(program):
        for holder in [node, *(getattr(node, "parameters", None) or [])]:
            yield from getattr(holder, "attributes", None) or []


def _first_free_slot(program) -> int:
    used = [
        slot
        for attribute in _attributes(program)
        if (slot := _slot_number(attribute)) is not None
    ]
    return max(used, default=-1) + 1


def _first_free_set(program) -> int:
    used = []
    for attribute in _attributes(program):
        arguments = getattr(attribute, "arguments", None) or []
        if str(getattr(attribute, "name", "")).lower() in _SET_ATTRIBUTES and arguments:
            value = str(getattr(arguments[0], "value", "")).strip()
            if value.isdigit():
                used.append(int(value))
    # Resources without a set attribute are in set 0.
    return max(used, default=0) + 1


def _integer_attribute(name, value):
    return A.AttributeNode(name, [A.LiteralNode(value, A.PrimitiveType("int"))])


def _globals(program):
    yield program.global_variables
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        yield stage.local_variables


def _rename(body, old, new):
    for node, *_ in ordered_nodes(body):
        if isinstance(node, A.IdentifierNode) and node.name == old:
            node.name = new
            node.identifier = new


class _Binder:
    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.counts = _declared_names(program)
        self.vulkan = target in _VULKAN_TARGETS
        self.slot = (
            _first_free_set(program) if self.vulkan else _first_free_slot(program)
        )
        self.index = 0
        self.records = []

    def name_for(self, preferred):
        if preferred and self.counts.get(preferred, 0) <= 1:
            return preferred
        stem = preferred or _INLINE_NAME
        index = 0
        while f"{stem}_{index}" in self.counts:
            index += 1
        name = f"{stem}_{index}"
        self.counts[name] = 1
        return name

    def bind(self, state, name, label):
        """The slot attributes of the next fixed sampler: its own Vulkan set, or the next sampler slot.

        The generators read the register, binding or combined uniforms each sampler got back from their output.
        """
        if state.coord == "pixel":
            raise FixedSamplerCoordinatesUnsupportedError(self.target, label)
        if self.target in BORDERLESS_TARGETS and addresses_border(state):
            raise FixedSamplerStateUnsupportedError(
                self.target,
                label,
                BORDERLESS_TARGETS[self.target],
            )
        if self.target in _SELF_BINDING_TARGETS:
            attributes = []
        elif self.vulkan:
            attributes = [
                _integer_attribute("set", self.slot),
                _integer_attribute("binding", self.index),
            ]
            self.index += 1
        elif self.target == "slang":
            # Its generator counts registers in the order of the declarations, where the fixed samplers come first.
            register = A.IdentifierNode(f"s{self.slot}")
            attributes = [A.AttributeNode("register", [register])]
            self.slot += 1
        else:
            attributes = [_integer_attribute("sampler", self.slot)]
            self.slot += 1
        self.records.append({"name": name, "state": _state_json(state)})
        return attributes

    def run(self):
        for declarations in _globals(self.program):
            for node in declarations:
                state = fixed_declaration_state(node)
                if state is not None:
                    node.attributes = [
                        *node.attributes,
                        *self.bind(state, node.name, f"'{node.name}'"),
                    ]
                    node.initial_value = None
                    node.qualifiers = [
                        q
                        for q in node.qualifiers
                        if str(q).lower() not in _DROPPED_QUALIFIERS
                    ]
        constants = getattr(self.program, "constants", None) or []
        for node in list(constants):
            value = getattr(node, "value", None)
            if is_sampler_type(getattr(node, "const_type", None)) and (
                is_sampler_constructor(value)
            ):
                constants.remove(node)
                self.declare(decode_sampler_state(value), node.name, f"'{node.name}'")
        for function in list(iter_functions(self.program)):
            self.bind_function(function)
        return self.records

    def bind_function(self, function):
        removals = []
        for node, owner, field, key in list(
            ordered_nodes(function.body, function, "body")
        ):
            state = fixed_declaration_state(node)
            if state is not None and owner is not None and key is not None:
                name = self.name_for(node.name)
                self.declare(state, name, f"'{node.name}'")
                if name != node.name:
                    _rename(function.body, node.name, name)
                removals.append((getattr(owner, field), key))
            elif is_sampler_constructor(node) and not isinstance(owner, A.VariableNode):
                name = self.name_for(None)
                self.declare(decode_sampler_state(node), name, "sampler(...)")
                set_child(owner, field, key, A.IdentifierNode(name))
        for statements, index in sorted(removals, key=lambda item: -item[1]):
            statements.pop(index)

    def declare(self, state, name, label):
        attributes = self.bind(state, name, label)
        self.program.global_variables.append(
            A.VariableNode(name, A.NamedType("sampler"), attributes=attributes)
        )


def _state_json(state):
    record = asdict(state)
    if record["lod_clamp"] is not None:
        record["lod_clamp"] = list(record["lod_clamp"])
    return record


def bind_fixed_samplers(program, target):
    """Turn every fixed sampler of ``program`` into a bound sampler for ``target``; returns the state records."""
    target = str(target or "").lower()
    if (target not in BINDING_TARGETS and target != _WEBGL) or not isinstance(
        program, A.ShaderNode
    ):
        return []
    records = _Binder(program, target).run()
    if records:
        program.annotations[ANNOTATION] = records
    return records


def fixed_sampler_header(records):
    """The ``// crosstl-fixed-samplers:`` header line for ``records``, or ``""`` when there are none."""
    if not records:
        return ""
    payload = {"samplers": records, "schemaVersion": FIXED_SAMPLER_SCHEMA_VERSION}
    return FIXED_SAMPLER_PREFIX + json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    )
