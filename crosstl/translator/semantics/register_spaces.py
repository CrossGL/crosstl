"""HLSL registers with a register space, as bindings of GLSL's descriptor sets.

Direct3D numbers constant buffers (``b``), shader resources (``t``), unordered-access views (``u``) and samplers (``s``)
apart in each register space. GLSL has one number for each resource of a descriptor set, so
``register(t0, space1)`` beside ``register(u0, space1)`` named one binding twice, and the output was refused.

:func:`settle_register_spaces` gives the resources of a space other numbers where the source's clash. They follow the
rule of SPIR-V output (:mod:`..codegen.spirv_hlsl_registers`): in the order b, t, u, s and then by number, each keeps
its number while it is free in the set and otherwise takes the next free one. An array takes one number, as in Vulkan.
Two resources at one register keep it, and the generator refuses them. Space 0 is where a register without a space lies,
so ``space0`` goes away and the generator numbers both alike.
"""

from __future__ import annotations

from itertools import pairwise

from .. import ast as A
from .aliased_buffers import is_aliased_buffer
from .storage_blocks import _walk
from .vulkan_hlsl import VULKAN_HLSL

__all__ = ["bind_combined_register_arrays", "settle_register_spaces"]

_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
# With one of these a resource has a number of its own.
_EXACT = frozenset({"binding", "group", "set", "space", "vk_binding"})
_CLASSES = {"b": 0, "t": 1, "u": 2, "s": 3}


def settle_register_spaces(program, target) -> int:
    """Number the registers of each space of ``program`` apart for GLSL targets; returns how many moved."""
    if str(target or "") not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    spaces = {}
    for node in _resources(program):
        attributes = getattr(node, "attributes", None) or []
        if any(str(getattr(a, "name", "")).lower() in _EXACT for a in attributes):
            continue
        for attribute in attributes:
            register = _register(attribute)
            if register is not None:
                space, *place = register
                spaces.setdefault(space, []).append((*place, attribute))
    moved = 0
    for space, registers in spaces.items():
        if space == 0:
            for *_place, attribute in registers:
                attribute.arguments = attribute.arguments[:1]
            continue
        used, chosen = _exact_bindings(program, space), {}
        for kind, number, attribute in sorted(registers, key=lambda item: item[:2]):
            place = chosen.get((kind, number))
            if place is None:
                place = number
                while place in used:
                    place += 1
                used.add(place)
                chosen[kind, number] = place
            if place != number:
                letter = _text(attribute.arguments[0])[0]
                attribute.arguments = [
                    A.IdentifierNode(f"{letter}{place}"),
                    *attribute.arguments[1:],
                ]
                moved += 1
    return moved


def _resources(program):
    return [
        *(getattr(program, "cbuffers", None) or []),
        *(getattr(program, "global_variables", None) or []),
    ]


def _text(argument):
    return str(getattr(argument, "name", getattr(argument, "value", argument)))


def _register(attribute, *, implicit_space=False):
    """The space, class order and number of ``@register(t0, space1)``, or ``None``."""
    if str(getattr(attribute, "name", "")).lower() != "register":
        return None
    arguments = getattr(attribute, "arguments", None) or []
    if implicit_space and len(arguments) == 1:
        register, space = _text(arguments[0]).lower(), "space0"
    elif len(arguments) == 2:
        register, space = (_text(argument).lower() for argument in arguments)
    else:
        return None
    if register[:1] not in _CLASSES or not register[1:].isdigit():
        return None
    if not space.startswith("space") or not space[5:].isdigit():
        return None
    return int(space[5:]), _CLASSES[register[0]], int(register[1:])


def _exact_bindings(program, space):
    """The numbers that ``@set(space) @binding(n)`` takes in ``program``."""
    used = set()
    for node in _resources(program):
        numbers = {
            str(attribute.name).lower(): _text(attribute.arguments[0])
            for attribute in getattr(node, "attributes", None) or []
            if getattr(attribute, "arguments", None)
        }
        descriptor_set = numbers.get("set", numbers.get("space", numbers.get("group")))
        binding = numbers.get("binding", "")
        if descriptor_set == str(space) and binding.isdigit():
            used.add(int(binding))
    return used


def bind_combined_register_arrays(program, target):
    """Recover combined array bindings in HLSL written for DXC -spirv.

    A Vulkan descriptor array occupies just one binding. DXC can pair tN and
    sN even when another buffer starts *inside* the Direct3D range. Require
    Vulkan specialization constants, an actual overlap and unambiguous pairs.
    Leave ordinary register allocation alone.
    """
    if target not in {"vulkan", "opengl", "directx"} or not isinstance(
        program, A.ShaderNode
    ):
        return
    if target == "directx" and program.get_annotation(VULKAN_HLSL):
        return
    if not any(
        getattr(attribute, "name", None) == "constant_id"
        for constant in getattr(program, "constants", None) or ()
        for attribute in getattr(constant, "attributes", None) or ()
    ):
        return
    registers = {}
    for node in _resources(program):
        slot = None
        for attr in getattr(node, "attributes", None) or ():
            name = getattr(attr, "name", None)
            if name in _EXACT:
                return
            if name != "register":
                continue
            if slot is not None:
                return
            slot = _register(attr, implicit_space=True)
            if slot is None or slot in registers or is_aliased_buffer(node):
                return
            registers[slot] = node
    for key, following in pairwise(sorted(registers)):
        space, kind, binding = key
        if kind != _CLASSES["t"] or key[:2] != following[:2]:
            continue
        image = registers[key]
        sampler = registers.get((space, _CLASSES["s"], binding))
        count = _array_length(image)
        if not sampler or binding + count <= following[2]:
            continue
        if count != _array_length(sampler) or not _combined_types(image, sampler):
            continue
        adjacent = _adjacent_buffers(registers, space, binding, count)
        if not adjacent or not _sampled_together(program, image.name, sampler.name):
            continue
        if target == "vulkan":
            for node in (image, sampler):
                node.attributes.append(
                    A.AttributeNode("vk_binding", [_number(binding), _number(space)])
                )
        elif target == "directx":
            # These are Vulkan bindings. The HLSL allocator can place the
            # buffers after the full t-register range and any fixed registers.
            for slot, buffer in adjacent:
                buffer.attributes = [
                    a for a in buffer.attributes if a.name != "register"
                ]
                buffer.attributes.extend(
                    [
                        A.AttributeNode("binding", [_number(slot)]),
                        A.AttributeNode("set", [_number(space)]),
                    ]
                )
                buffer.add_annotation("vulkan.source_binding", (space, slot))
        elif space == 0:
            # Nonzero spaces already use the one-binding-per-array rule.
            # GLSL combines both halves into one uniform with all N elements.
            image.attributes.append(A.AttributeNode("binding", [_number(binding)]))


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _array_length(node):
    var_type = getattr(node, "var_type", None)
    size = var_type.size if isinstance(var_type, A.ArrayType) else None
    value = getattr(size, "value", None)
    return int(value) if str(value).isdigit() else 1


def _combined_types(image, sampler):
    texture = getattr(image.var_type.element_type, "name", "").lower()
    return (
        texture.startswith("texture")
        and not texture.endswith(("buffer", "ms", "msarray"))
        and getattr(sampler.var_type.element_type, "name", "") == "sampler"
    )


def _adjacent_buffers(registers, space, binding, count):
    """Only allow distinct Vulkan slots with plain buffers inside the t range."""
    occupied, buffers = set(), []
    for (other_space, kind, index), node in registers.items():
        if other_space != space:
            continue
        if index == binding and kind == _CLASSES["s"]:
            continue
        if index in occupied or index < binding < index + _array_length(node):
            return []
        occupied.add(index)
        if binding < index < binding + count and kind in (_CLASSES["s"], _CLASSES["t"]):
            if (
                kind != _CLASSES["t"]
                or not isinstance(node, A.VariableNode)
                or getattr(node.var_type, "name", None) != "StructuredBuffer"
            ):
                return []
            buffers.append((index, node))
    return buffers


def _sampled_together(program, image, sampler):
    """A combined GLSL sampler must use the same index for both halves."""
    uses, paired = set(), set()
    for node in _walk(program):
        if isinstance(node, A.IdentifierNode) and node.name in (image, sampler):
            uses.add(id(node))
        if not isinstance(node, A.FunctionCallNode) or len(node.arguments) < 2:
            continue
        if getattr(node.function, "name", "") not in {
            "texture",
            "textureLod",
            "textureGrad",
        }:
            continue
        left, right = node.arguments[:2]
        if not isinstance(left, A.ArrayAccessNode) or not isinstance(
            right, A.ArrayAccessNode
        ):
            continue
        if (
            getattr(left.array_expr, "name", "") != image
            or getattr(right.array_expr, "name", "") != sampler
        ):
            continue
        key = _index_key(left.index_expr)
        if key is None or key != _index_key(right.index_expr):
            return False
        paired.update((id(left.array_expr), id(right.array_expr)))
    return bool(uses) and uses == paired


def _index_key(index):
    """Only equate indices whose evaluation cannot have side effects."""
    nonuniform = isinstance(index, A.FunctionCallNode)
    if nonuniform:
        if (
            getattr(index.function, "name", "") != "NonUniformResourceIndex"
            or len(index.arguments) != 1
        ):
            return None
        index = index.arguments[0]
    if isinstance(index, A.LiteralNode):
        return nonuniform, "literal", index.value
    if isinstance(index, A.IdentifierNode):
        return nonuniform, "identifier", index.name
    if isinstance(index, A.MemberAccessNode) and isinstance(
        index.object_expr, A.IdentifierNode
    ):
        return nonuniform, "member", index.object_expr.name, index.member
    return None
