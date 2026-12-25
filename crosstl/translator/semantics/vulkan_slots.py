"""Descriptor slots that hold for Vulkan alone: ``@ vk_binding(binding[, set])``.

HLSL and Slang number a resource twice. ``register(t0)`` is its Direct3D register, in a class of its own for constant
buffers, textures, storage buffers and samplers. ``[[vk::binding(4)]]`` is its slot in a Vulkan descriptor set, which
all kinds of resources share. The importers keep the second as ``@ vk_binding``, also where it is the slot that slangc
gives a parameter by its place in the module. A missing set is 0, as in DXC.

HLSL and Metal output number resources by kind and leave ``vk_binding`` alone. The SPIR-V generator reads it
(:mod:`..codegen.spirv_hlsl_registers`), and so does the Slang generator, which writes both numbers. Rust and WGSL
output have one number too, the Vulkan one: :func:`bind_vulkan_slots` makes it the resource's ``@ binding`` and
``@ set`` there, in place of the register. GLSL output does the same when the program holds a buffer reference, which
only GLSL for Vulkan has.

DXC lets a texture and a sampler share one slot as a combined image sampler, which these three languages cannot
declare. :func:`vulkan_slots` then names no slots, and the generators number the resources.
"""

from __future__ import annotations

from .. import ast as A
from .storage_blocks import _walk

__all__ = ["bind_vulkan_slots", "vulkan_slots"]

_TARGETS = frozenset({"rust", "wgsl"})
_REPLACED = frozenset({"vk_binding", "register"})


def bind_vulkan_slots(program, target) -> int:
    """Bind the resources of ``program`` to their ``vk_binding`` slots in place; returns how many it bound."""
    if not isinstance(program, A.ShaderNode):
        return 0
    if target not in _TARGETS and not (target == "opengl" and _for_vulkan(program)):
        return 0
    nodes = [node for node in _walk(program) if _attribute(node, "vk_binding")]
    slots = vulkan_slots(nodes)
    for node in nodes:
        if id(node) not in slots:
            continue
        descriptor_set, binding = slots[id(node)]
        node.attributes = [
            *(
                attribute
                for attribute in node.attributes
                if str(getattr(attribute, "name", "")).lower() not in _REPLACED
            ),
            _index_attribute("set", descriptor_set),
            _index_attribute("binding", binding),
        ]
    return len(slots)


def _for_vulkan(program):
    """Whether GLSL output of ``program`` is for Vulkan alone: OpenGL has no buffer references."""
    return any(_attribute(struct, "buffer_reference") for struct in program.structs)


def vulkan_slots(nodes) -> dict:
    """``{id(node): (set, binding)}`` for the ``nodes`` with a ``vk_binding``, empty when two name one slot."""
    slots = {}
    for node in nodes:
        attribute = _attribute(node, "vk_binding")
        if attribute is None or _attribute(node, "binding") is not None:
            continue
        numbers = [_index(argument) for argument in attribute.arguments]
        if None in numbers or len(numbers) not in (1, 2):
            return {}
        descriptor_set = numbers[1] if len(numbers) == 2 else 0
        slots[id(node)] = (descriptor_set, numbers[0])
    return slots if len(set(slots.values())) == len(slots) else {}


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _index(argument):
    value = getattr(argument, "value", None)
    if isinstance(value, bool):
        return None
    text = str(value).strip()
    return int(text) if text.isdigit() else None


def _index_attribute(name, value):
    return A.AttributeNode(name, [A.LiteralNode(value, A.PrimitiveType("int"))])
