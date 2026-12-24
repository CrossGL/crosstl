"""The Vulkan slots slangc gives the resources of a Slang module that names none.

Slang binds a global parameter without ``[[vk::binding]]`` or ``register`` itself. For SPIR-V and GLSL each one takes
the next binding of descriptor set 0 in declaration order (Slang User's Guide, "Global Shader Parameters"), whatever
its kind. An array of resources takes one binding, and an append or consume buffer a second one for its counter.
CrossGL lists a program's constant buffers apart from its other resources, so the generators, which number resources
themselves, cannot see that ``cbuffer Params`` stands between two buffers.

:func:`bind_parameters_in_order` writes the slots down as CrossGL's ``@vk_binding``, the attribute the HLSL importer
uses for ``[[vk::binding]]``, in a module that holds a constant buffer block and other resources. HLSL and Metal output
keep their own numbers per kind of resource, as slangc's do. It leaves a module alone when a declaration names its own
binding or register, and when it holds a parameter whose bindings depend on more than its order: a parameter block,
which has a descriptor set of its own, a structure that may hold resources, or a loose ``uniform`` value, which goes to
a constant buffer slangc adds. An imported module may declare parameters too, so ``import`` has the same effect.
"""

from __future__ import annotations

import re

from .SlangAst import AssignmentNode, StructNode, VariableNode

__all__ = [
    "VULKAN_SLOT_ATTRIBUTE",
    "bind_parameters_in_order",
    "holds_binding",
    "resource_slots",
]

# The attribute CrossGL keeps for a slot that holds in Vulkan alone, as the HLSL importer writes ``[[vk::binding]]``.
VULKAN_SLOT_ATTRIBUTE = "vk_binding"

_COUNTED_BUFFERS = frozenset({"AppendStructuredBuffer", "ConsumeStructuredBuffer"})
_RESOURCE = re.compile(
    r"(?:RW|RasterizerOrdered|W)?(?:Texture(?:1D|2D|3D|Cube)(?:MS)?(?:Array)?|Buffer|StructuredBuffer|ByteAddressBuffer)"
    r"|(?:Sampler(?:1D|2D|3D|Cube)(?:MS)?(?:Array)?(?:Shadow)?)|SamplerState|SamplerComparisonState"
    r"|AppendStructuredBuffer|ConsumeStructuredBuffer|ConstantBuffer|TextureBuffer"
    r"|RaytracingAccelerationStructure"
)
# Module variables with storage of their own instead of a binding.
_UNBOUND_QUALIFIERS = frozenset(
    {"static", "groupshared", "const", "extern", "thread_local"}
)
_BINDING_ATTRIBUTES = (
    "vk::binding",
    "vk::shader_record",
    "vk::input_attachment_index",
    "gl::binding",
)


def bind_parameters_in_order(ast) -> int:
    """Give the resources of ``ast`` the bindings slangc gives them; returns how many it wrote."""
    blocks = list(getattr(ast, "cbuffers", None) or [])
    variables = list(getattr(ast, "global_vars", None) or [])
    if getattr(ast, "imports", None):
        return 0
    slots = []
    for declaration in _in_order(variables, blocks):
        taken = _slots(declaration)
        if taken is None:
            return 0
        if taken:
            slots.append((declaration, taken))
    constants = sum(_is_constant_block(declaration) for declaration, _taken in slots)
    if constants in (0, len(slots)):
        return 0
    binding = 0
    for declaration, taken in slots:
        attributes = [*(getattr(declaration, "attributes", None) or [])]
        attributes.append(
            {"name": VULKAN_SLOT_ATTRIBUTE, "arguments": [str(binding), "0"]}
        )
        declaration.attributes = attributes
        binding += taken
    return len(slots)


def _in_order(variables, blocks):
    """The declarations as the module lists them: each block knows how many variables stand before it."""
    merged, start = [], 0
    for block in blocks:
        end = getattr(block, "preceding_variables", None)
        if end is None:
            # A GLSL interface block, which slangc accepts as well.
            return [None]
        merged += [*variables[start:end], block]
        start = end
    return merged + variables[start:]


def _is_constant_block(declaration):
    """Whether ``declaration`` is a ``cbuffer`` or a ``ConstantBuffer<T>``."""
    return isinstance(declaration, StructNode) or str(
        getattr(declaration, "vtype", "")
    ).startswith("ConstantBuffer<")


def resource_slots(kind) -> int:
    """How many bindings a resource of the type ``kind`` takes; 0 for a type that is no resource."""
    name = str(kind).split("<", 1)[0].split("[", 1)[0].strip()
    if not _RESOURCE.fullmatch(name):
        return 0
    return 2 if name in _COUNTED_BUFFERS else 1


def holds_binding(declaration) -> bool:
    """Whether a module variable is a parameter the host supplies, rather than storage of the shader."""
    if isinstance(declaration, AssignmentNode):
        declaration = declaration.left
    qualifiers = {
        str(item).strip().lower()
        for item in getattr(declaration, "qualifiers", None) or []
    }
    return not qualifiers & _UNBOUND_QUALIFIERS


def _slots(declaration):
    """How many bindings ``declaration`` takes, or ``None`` when its order alone does not settle them."""
    if isinstance(declaration, AssignmentNode):
        declaration = declaration.left
    if isinstance(declaration, StructNode):
        if getattr(declaration, "glsl_block_kind", None) is not None:
            return None
    elif not isinstance(declaration, VariableNode):
        return None
    if getattr(declaration, "register", None) or getattr(
        declaration, "registers", None
    ):
        return None
    for attribute in getattr(declaration, "attributes", None) or []:
        name = str(attribute.get("name", "")).lower()
        if name == "vk::push_constant":
            return 0
        if name == VULKAN_SLOT_ATTRIBUTE:
            # A part of a parameter block, which has a descriptor set of its own.
            return 0
        if name in _BINDING_ATTRIBUTES:
            return None
    qualifiers = {str(item).strip().lower() for item in declaration.qualifiers or []}
    if any("(" in qualifier for qualifier in qualifiers):
        return None
    if isinstance(declaration, StructNode):
        return 1
    if qualifiers & _UNBOUND_QUALIFIERS:
        return 0
    name = str(declaration.vtype).split("<", 1)[0].strip()
    if not _RESOURCE.fullmatch(name):
        return None
    return 2 if name in _COUNTED_BUFFERS else 1
