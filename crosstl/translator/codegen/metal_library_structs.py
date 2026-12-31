"""Plain-data structures that the Metal standard library declares in namespace ``metal``.

``<metal_stdlib>`` declares the per-patch tessellation factors a compute kernel writes for a tessellated draw
(Metal Shading Language Specification, section 2.18 "Per-Patch Tessellation Factors Structure",
``metal_tessellation``) and the indirect draw and dispatch argument records (``metal_graphics``,
``metal_compute``). Their layout is fixed by the Metal API. The Metal importer declares the ones a unit uses as
CrossGL structures with these members; the Metal generator emits no declaration for a CrossGL structure that
matches one exactly (:func:`is_metal_library_struct`), because Metal code that declares the name again makes
every unqualified use ambiguous under ``using namespace metal``.
"""

from ..ast import ParameterNode, VariableNode

SWIFT_UI_LAYER = "SwiftUI_Layer"

# name -> ((element type, member name, array length or None), ...), in declaration order, as the Metal
# standard library headers declare them.
METAL_LIBRARY_STRUCTS = {
    "MTLQuadTessellationFactorsHalf": (
        ("half", "edgeTessellationFactor", 4),
        ("half", "insideTessellationFactor", 2),
    ),
    "MTLTriangleTessellationFactorsHalf": (
        ("half", "edgeTessellationFactor", 3),
        ("half", "insideTessellationFactor", None),
    ),
    "MTLDrawPatchIndirectArguments": (
        ("uint", "patchCount", None),
        ("uint", "instanceCount", None),
        ("uint", "patchStart", None),
        ("uint", "baseInstance", None),
    ),
    "MTLDrawPrimitivesIndirectArguments": (
        ("uint", "vertexCount", None),
        ("uint", "instanceCount", None),
        ("uint", "vertexStart", None),
        ("uint", "baseInstance", None),
    ),
    "MTLDrawIndexedPrimitivesIndirectArguments": (
        ("uint", "indexCount", None),
        ("uint", "instanceCount", None),
        ("uint", "indexStart", None),
        ("uint", "baseVertex", None),
        ("uint", "baseInstance", None),
    ),
    "MTLDispatchThreadgroupsIndirectArguments": (("uint", "threadgroupsPerGrid", 3),),
    "MTLDispatchThreadsIndirectArguments": (
        ("uint", "threadsPerGrid", 3),
        ("uint", "threadsPerThreadgroup", 3),
    ),
    # What an instance acceleration structure is built from (<metal_raytracing>).
    "MTLAccelerationStructureInstanceDescriptor": (
        ("packed_float3", "transformationMatrix", 4),
        ("uint", "options", None),
        ("uint", "mask", None),
        ("uint", "intersectionFunctionTableOffset", None),
        ("uint", "accelerationStructureIndex", None),
    ),
    "MTLAccelerationStructureUserIDInstanceDescriptor": (
        ("packed_float3", "transformationMatrix", 4),
        ("uint", "options", None),
        ("uint", "mask", None),
        ("uint", "intersectionFunctionTableOffset", None),
        ("uint", "accelerationStructureIndex", None),
        ("uint", "userID", None),
    ),
    "MTLAccelerationStructureMotionInstanceDescriptor": (
        ("uint", "options", None),
        ("uint", "mask", None),
        ("uint", "intersectionFunctionTableOffset", None),
        ("uint", "accelerationStructureIndex", None),
        ("uint", "userID", None),
        ("uint", "motionTransformsStartIndex", None),
        ("uint", "motionTransformsCount", None),
        ("uint", "motionStartBorderMode", None),
        ("uint", "motionEndBorderMode", None),
        ("float", "motionStartTime", None),
        ("float", "motionEndTime", None),
    ),
    # The range of commands an indirect command buffer executes, which a kernel writes after encoding them.
    "MTLIndirectCommandBufferExecutionRange": (
        ("uint", "location", None),
        ("uint", "length", None),
    ),
}

# CrossGL spellings of each element type. The instance descriptors have other types too: Metal declares some of
# their members with enumeration types, so the generated code declares its own structure of the same layout.
_CROSSGL_ELEMENT_SPELLINGS = {
    "half": frozenset({"half", "float16", "float16_t"}),
    "uint": frozenset({"uint", "uint32", "uint32_t"}),
}


def _type_name(type_node):
    if isinstance(type_node, str):
        return type_node.strip()
    name = getattr(type_node, "name", None)
    return name.strip() if isinstance(name, str) else None


def _array_length(type_node):
    size = getattr(type_node, "size", None)
    value = getattr(size, "value", size)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _member_matches(member, expected):
    element_type, member_name, length = expected
    if getattr(member, "name", None) != member_name:
        return False
    if getattr(member, "attributes", None) or getattr(member, "default_value", None):
        return False
    member_type = getattr(member, "member_type", None) or getattr(member, "vtype", None)
    if length is None:
        element = member_type
    else:
        element = getattr(member_type, "element_type", None)
        if element is None or _array_length(member_type) != length:
            return False
    return _type_name(element) in _CROSSGL_ELEMENT_SPELLINGS.get(element_type, ())


def _is_swift_ui_layer(node):
    if getattr(node, "name", None) != SWIFT_UI_LAYER:
        return False
    members = list(getattr(node, "members", None) or [])
    types = [
        getattr(member, "member_type", None) or getattr(member, "vtype", None)
        for member in members
    ]
    return (
        [member.name for member in members] == ["tex", "info"]
        and str(_type_name(types[0])).lower() in {"texture2d", "sampler2d"}
        and _array_length(types[1]) == 5
    )


def takes_swift_ui_layers(program, nodes_of):
    """Return whether ``program``, with ``nodes_of(program)`` in it, gets layers from SwiftUI, as the Metal importer declares them.

    SwiftUI hands a layer only to a function whose parameter has its own type, ``SwiftUI::Layer``, so the Metal
    generator names that type. A program that has a variable of the type fills the members itself.
    """
    return any(
        map(_is_swift_ui_layer, getattr(program, "structs", None) or [])
    ) and not any(
        isinstance(node, VariableNode)
        and not isinstance(node, ParameterNode)
        and _type_name(node.var_type) == SWIFT_UI_LAYER
        for node in nodes_of(program)
    )


def is_metal_library_struct(node):
    """Return whether CrossGL structure ``node`` is the Metal library structure of its name."""
    expected = METAL_LIBRARY_STRUCTS.get(getattr(node, "name", None))
    if expected is None:
        return False
    members = list(getattr(node, "members", None) or [])
    return len(members) == len(expected) and all(
        _member_matches(member, wanted) for member, wanted in zip(members, expected)
    )
