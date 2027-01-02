"""Vulkan descriptor slots for resources bound by HLSL ``register`` and ``vk::binding``.

The HLSL importer keeps a resource's bindings as ``@ register(t3, space1)`` and ``@ vk_binding(5, 2)``:

* ``vk_binding(binding[, set])`` is DXC's ``[[vk::binding(X, Y)]]``: it names the exact descriptor slot. A missing
  set is 0, also next to a ``register`` in another space: DXC 1.9 binds it that way.
* ``register(Xn[, spaceM])`` names register ``n`` of class ``X`` in space ``M``. The four classes (``b`` constant
  buffers, ``t`` shader resources, ``u`` unordered-access views, ``s`` samplers) are separate namespaces in Direct3D,
  while a Vulkan descriptor set has one, so ``b0`` and ``t0`` cannot both keep binding 0. Space ``M`` becomes
  descriptor set ``M``. Each resource keeps binding ``n`` when that binding of its set is free and otherwise takes
  the next free one. Resources are visited in class order (b, t, u, s), then register number, then declaration
  order, so the mapping does not depend on declaration order; the GLSL and Metal emitters use the same rule for
  their binding tables. An array of ``k`` resources holds registers ``n`` to ``n + k - 1`` and one descriptor
  binding with ``k`` descriptors.

Resources indexed by an MSL ``@ texture(n)`` or ``@ sampler(n)`` are placed after the registers, by the same rule
(:mod:`.spirv_argument_tables`): textures, then samplers, each keeping binding ``n`` when it is free.

Exact bindings (``@ binding``, ``@ buffer``, ``vk_binding``) are reserved before any register is placed. Two
resources of one class and space that claim the same register are rejected, as Direct3D rejects them. Two
``vk_binding`` resources may share one slot only as the halves of a combined image sampler: one sampled image and
one sampler. Vulkan lets separate ``OpTypeImage`` (Sampled 1) and ``OpTypeSampler`` variables with the same set and
binding consume one ``VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`` descriptor (the Vulkan specification, "Shader
Resource and Descriptor Type Correspondence"), and DXC emits that layout for this source.
"""

from __future__ import annotations

from ..refusals import VulkanRefusal
from ..semantics.aliased_buffers import aliased_memory, is_aliased_buffer
from ..semantics.argument_conditions import never_together
from ..semantics.descriptor_heaps import HEAP_ATTRIBUTE
from .glsl_hlsl_resources import HlslRegisterOverlapError
from .hlsl_entry_arguments import (
    ENTRY_ARGUMENT_ANNOTATION,
    GRAPHICS_ARGUMENT_ANNOTATION,
)
from .spirv_argument_tables import argument_table_index, place_argument_table_slots
from .spirv_entry_resources import spirv_entry_scope, spirv_entry_scopes_meet

__all__ = [
    "HLSL_REGISTER_CLASS_ORDER",
    "is_displaced_argument",
    "place_displaced_arguments",
    "reserve_exact_binding",
    "reserve_hlsl_descriptor_slots",
]

HLSL_REGISTER_CLASS_ORDER = {"b": 0, "t": 1, "u": 2, "s": 3}
EXACT_BINDING_ATTRIBUTES = {"binding", "buffer", "texture", "sampler"}
GLOBAL_ARGUMENT_TABLES = {"texture": 1, "sampler": 2}


def _arguments(attr):
    arguments = getattr(attr, "arguments", None)
    if arguments is None:
        arguments = getattr(attr, "args", None)
    return list(arguments or [])


def _text(codegen, value):
    text = codegen.attribute_value_to_string(value)
    return None if text is None else str(text).strip().lower()


def _space(codegen, value):
    text = _text(codegen, value)
    if text is None or not text.startswith("space") or not text[5:].isdigit():
        raise VulkanRefusal(f"Invalid HLSL register space '{text}'")
    return int(text[5:])


def _register(codegen, node):
    """``(class, index, space)`` of a node's ``register`` attribute, or ``None``."""
    selected = None
    for attr in getattr(node, "attributes", None) or []:
        if str(getattr(attr, "name", "") or "").lower() != "register":
            continue
        arguments = _arguments(attr)
        if not arguments or len(arguments) > 2:
            continue
        text = _text(codegen, arguments[0])
        if not text:
            continue
        register_class, digits = text[:1], text[1:]
        if register_class not in HLSL_REGISTER_CLASS_ORDER or not digits.isdigit():
            continue
        space = _space(codegen, arguments[1]) if len(arguments) == 2 else 0
        selected = (register_class, int(digits), space)
    return selected


def _vk_binding(codegen, node):
    """``(set, binding)`` of a node's ``vk_binding`` attribute, or ``None``."""
    for attr in getattr(node, "attributes", None) or []:
        if str(getattr(attr, "name", "") or "").lower() != "vk_binding":
            continue
        arguments = _arguments(attr)
        if not arguments or len(arguments) > 2:
            raise VulkanRefusal("vk::binding takes a binding and an optional set")
        values = [codegen.literal_int_argument(argument) for argument in arguments]
        if any(value is None or value < 0 for value in values):
            raise VulkanRefusal("vk::binding needs non-negative integer arguments")
        binding = values[0]
        descriptor_set = values[1] if len(values) == 2 else 0
        return descriptor_set, binding
    return None


def _bound_exactly(codegen, node):
    return any(
        str(getattr(attr, "name", "") or "").lower() in {"binding", "buffer"}
        and _arguments(attr)
        for attr in getattr(node, "attributes", None) or []
    )


def _has_exact_binding(codegen, node):
    return any(
        str(getattr(attr, "name", "") or "").lower() in EXACT_BINDING_ATTRIBUTES
        and _arguments(attr)
        for attr in getattr(node, "attributes", None) or []
    ) or any(
        codegen.explicit_interface_integer_attribute(node, name) is not None
        for name in ("set", "group", "space")
    )


def _register_count(codegen, node):
    """The number of registers a resource holds: its array size, or 1."""
    size = getattr(node, "array_size", None)
    if size is None:
        var_type = getattr(node, "var_type", getattr(node, "vtype", None))
        size = getattr(var_type, "size", None)
    if size is None:
        return 1
    count = codegen.literal_int_argument(size)
    return count if count is not None and count > 0 else 1


SEPARATE_SAMPLER_TYPES = {"sampler", "samplershadow"}
NON_COMBINABLE_IMAGE_SUFFIXES = ("buffer", "ms", "msarray")


def _combined_sampler_half(node):
    """``"sampler"`` or ``"image"`` when ``node`` can be one half of a combined image sampler, else ``None``."""
    var_type = getattr(node, "var_type", getattr(node, "vtype", None))
    while getattr(var_type, "element_type", None) is not None:
        var_type = var_type.element_type
    name = str(getattr(var_type, "name", var_type) or "").strip().lower()
    if name in SEPARATE_SAMPLER_TYPES:
        return "sampler"
    if name.startswith(("sampler", "texture")) and not name.endswith(
        NON_COMBINABLE_IMAGE_SUFFIXES
    ):
        return "image"
    return None


def reserve_exact_binding(codegen, key, node, name):
    """Reserve the exact ``(set, binding)`` slot ``key`` for ``node``.

    A second claimant is accepted as the other half of a combined image sampler, or when no entry point takes both
    claimants (:mod:`.spirv_entry_resources`); the claimants are then recorded in ``codegen.shared_binding_nodes``
    so the slot can be handed out to each of them.
    """
    occupants = codegen.binding_occupants
    shared = codegen.shared_binding_nodes
    half = _combined_sampler_half(node)
    scope = spirv_entry_scope(node)
    if is_aliased_buffer(node):
        # Buffers that share one memory (semantics/aliased_buffers.py) all take its slot.
        shared.add(id(node))
        codegen.aliased_buffer_names.add(name)
        memory = aliased_memory(node)
        if codegen.aliased_slots.get(memory) == key:
            return
        codegen.aliased_slots[memory] = key
    if key in codegen.reserved_resource_bindings:
        claim = occupants.get(key)
        rivals = (
            None
            if claim is None
            else [
                occupant_half
                for occupant_half, _, occupant_scope in claim
                if spirv_entry_scopes_meet(codegen, occupant_scope, scope, node)
            ]
        )
        if rivals is None or (
            rivals and (half is None or None in rivals or half in rivals)
        ):
            raise VulkanRefusal(
                f"Duplicate SPIR-V resource binding set {key[0]} binding {key[1]} ({name})"
            )
        claim.append((half, id(node), scope))
        shared.update(node_id for _, node_id, _ in claim)
        return
    codegen.reserved_resource_bindings.add(key)
    occupants[key] = [(half, id(node), scope)]


def is_displaced_argument(codegen, holders, node):
    """Whether ``node``, a parameter of an entry point by its Metal index, needs another slot than ``holders``.

    The vertex and the fragment function of one pipeline have argument tables of their own, so both may name one index
    (:mod:`.spirv_pipeline_slots`). Two parameters of one entry point may when a pipeline has one of them.
    """
    get = getattr(node, "get_annotation", None)
    if (
        not callable(get)
        or not (get(GRAPHICS_ARGUMENT_ANNOTATION) or get(ENTRY_ARGUMENT_ANNOTATION))
        or is_aliased_buffer(node)
        or codegen.explicit_interface_integer_attribute(node, "binding") is not None
    ):
        return False
    scope = spirv_entry_scope(node)
    rivals = [
        holder
        for holder in holders
        if spirv_entry_scopes_meet(codegen, spirv_entry_scope(holder), scope)
    ]
    return bool(rivals) and all(
        never_together(rival, node)
        or (scope and scope.isdisjoint(spirv_entry_scope(rival) or scope))
        for rival in rivals
    )


def place_displaced_arguments(codegen, displaced, awaited):
    """Give each ``(slot, node)`` the next free binding of its set; return ``{id(node): (set, binding)}``.

    ``awaited`` are the slots that other parameters of the entry points name.
    """
    slots = {}
    for (descriptor_set, binding), node in displaced:
        while (descriptor_set, binding) in awaited | codegen.reserved_resource_bindings:
            binding += 1
        slot = descriptor_set, binding
        reserve_exact_binding(codegen, slot, node, node.name)
        slots[id(node)] = slot
    return slots


def _next_free_binding(codegen, descriptor_set, start):
    binding = start
    while (descriptor_set, binding) in codegen.reserved_resource_bindings:
        binding += 1
    return binding


# slangc's bindings of the heaps, in a descriptor set of their own.
_SLANG_HEAP_BINDINGS = {"sampler": 0, "combined": 1, "resource": 2}


def _descriptor_heap(node):
    """``(heap, whether Slang names it)`` for an array that views a descriptor heap, or ``None``."""
    for attr in getattr(node, "attributes", None) or []:
        if attr.name == HEAP_ATTRIBUTE:
            heap, *source = (argument.name for argument in attr.arguments)
            return heap, source == ["slang"]
    return None


def _place_descriptor_heaps(codegen, nodes):
    """Give the arrays of each descriptor heap one binding, behind every binding the program states, as DXC does."""
    slots = {}
    heaps = [(node, *found) for node in nodes if (found := _descriptor_heap(node))]
    reserved = codegen.reserved_resource_bindings
    sets = {descriptor_set for descriptor_set, _ in reserved} | {0}
    free_set = next(number for number in range(len(sets) + 1) if number not in sets)
    for heap, binding in reversed(list(_SLANG_HEAP_BINDINGS.items())):
        views = [(node, slang) for node, kind, slang in heaps if kind == heap]
        if not views:
            continue
        if views[0][1]:
            slot = (free_set, binding)
        else:
            stated = [number for in_set, number in reserved if in_set == 0]
            slot = (0, max(stated, default=-1) + 1)
        reserved.add(slot)
        slots.update((id(node), slot) for node, _ in views)
    return slots


def _claim_registers(codegen, claimed, register, count, name, scope):
    """Note that the entry points ``scope`` see ``name`` at ``count`` registers, which none of them may use twice."""
    register_class, index, space = register
    for number in range(index, index + count):
        claims = claimed.setdefault((register_class, number, space), [])
        for other, other_scope in claims:
            if spirv_entry_scopes_meet(codegen, scope, other_scope):
                raise HlslRegisterOverlapError(
                    f"HLSL resources '{other}' and '{name}' both claim register "
                    f"{register_class}{number} in space{space}"
                )
        claims.append((name, scope))


def reserve_hlsl_descriptor_slots(
    codegen, nodes, skip=lambda node: False, scope=lambda node: None
):
    """Assign the descriptor slots of resources bound by ``vk_binding``, ``register``, ``texture`` or ``sampler``.

    ``nodes`` are the program's descriptor-bound declarations in declaration order; ``skip(node)`` excludes those
    that take no descriptor (push-constant blocks), and ``scope(node)`` names the stage that declares a node (each
    stage has its own MSL argument tables). Returns ``{id(node): (set, binding)}``; the bindings are added to
    ``codegen.reserved_resource_bindings``.
    """
    nodes = list(nodes)
    slots = {}
    deferred = []
    indexed = []
    seen = set()
    for order, node in enumerate(nodes):
        if id(node) in seen or skip(node):
            continue
        table_index = argument_table_index(codegen, node, GLOBAL_ARGUMENT_TABLES)
        if table_index is not None and not _bound_exactly(codegen, node):
            seen.add(id(node))
            indexed.append((*table_index, order, scope(node), node))
            continue
        if _has_exact_binding(codegen, node):
            continue
        seen.add(id(node))
        register = _register(codegen, node)
        exact = _vk_binding(codegen, node)
        name = getattr(node, "name", "resource")
        if exact is not None:
            reserve_exact_binding(codegen, exact, node, name)
            slots[id(node)] = exact
        elif register is not None:
            deferred.append((register, order, node, name))
    claimed, aliased, placed = {}, {}, {}
    for register, _order, node, name in sorted(
        deferred,
        key=lambda entry: (
            HLSL_REGISTER_CLASS_ORDER[entry[0][0]],
            entry[0][1],
            entry[0][2],
            entry[1],
        ),
    ):
        if is_aliased_buffer(node):
            # Buffers that share one memory (semantics/aliased_buffers.py) all take the slot of the first.
            codegen.aliased_buffer_names.add(name)
            if register in aliased:
                slots[id(node)] = aliased[register]
                continue
        count = _register_count(codegen, node)
        _claim_registers(
            codegen, claimed, register, count, name, spirv_entry_scope(node)
        )
        if (register, count) in placed:
            # Another entry point's resource, which took the binding that this one has alone in its entry point too.
            slots[id(node)] = placed[register, count]
            continue
        descriptor_set = register[2]
        binding = _next_free_binding(codegen, descriptor_set, register[1])
        codegen.reserved_resource_bindings.add((descriptor_set, binding))
        slots[id(node)] = (descriptor_set, binding)
        placed[register, count] = slots[id(node)]
        if is_aliased_buffer(node):
            aliased[register] = slots[id(node)]
    slots.update(
        place_argument_table_slots(
            codegen,
            indexed,
            lambda slot, _node: slot in codegen.reserved_resource_bindings,
        )
    )
    slots.update(_place_descriptor_heaps(codegen, nodes))
    return slots
