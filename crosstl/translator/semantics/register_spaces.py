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

from .. import ast as A

__all__ = ["settle_register_spaces"]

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


def _register(attribute):
    """The space, class order and number of ``@register(t0, space1)``, or ``None``."""
    if str(getattr(attribute, "name", "")).lower() != "register":
        return None
    arguments = getattr(attribute, "arguments", None) or []
    if len(arguments) != 2:
        return None
    register, space = (_text(argument).lower() for argument in arguments)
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
