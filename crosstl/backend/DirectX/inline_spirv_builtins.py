"""Vulkan's built-in values in HLSL, which DXC names with attributes.

HLSL has no semantic for some of Vulkan's built-ins. DXC lets a program name one by its number in SPIR-V (DXC SPIR-V
code generation, "Inline SPIR-V")::

    [[vk::ext_builtin_input(24)]] static const uint3 groups;     // NumWorkgroups
    [[vk::ext_builtin_output(1)]] static float size;             // PointSize

To HLSL itself these are variables of the program that nothing sets, so every target read zero. The importer names
the CrossGL built-in where the program names such a variable (:func:`name_builtins`), and drops the declaration.
The type may differ in its sign only: ``uint`` for an ``int`` of CrossGL is a conversion at each read
(:func:`builtin_conversions`). Any other variable is refused, as is a number without a CrossGL built-in.

The attributes that place a variable in another storage class or decorate it are refused too: without them it is a
different variable. An extension or a capability is only a requirement on the module, which CrossGL keeps.

The older ``[[vk::builtin("BaseInstance")]] int first : A`` names the built-in of a parameter or of a member, whose
semantic then means nothing. Such an input was a user input of that semantic, which no stage writes
(:func:`place_builtins`). ``vk::ReadClock`` is CrossGL's ``clockARB`` or ``clockRealtimeEXT``.
"""

from __future__ import annotations

from ..common_ast import VariableNode

__all__ = [
    "builtin_conversions",
    "is_inline_builtin",
    "name_builtins",
    "place_builtins",
    "read_clock",
]

_INPUT, _OUTPUT = "vk::ext_builtin_input", "vk::ext_builtin_output"
_REQUIREMENTS = frozenset({"vk::ext_extension", "vk::ext_capability"})
# The names CrossGL takes from GLSL, with their types in HLSL, by the number of SPIR-V's BuiltIn (SPIR-V 1.6, 3.21).
_INPUTS = {
    7: ("gl_PrimitiveID", "int"),
    8: ("gl_InvocationID", "int"),
    9: ("gl_Layer", "int"),
    10: ("gl_ViewportIndex", "int"),
    13: ("gl_TessCoord", "float3"),
    14: ("gl_PatchVerticesIn", "int"),
    15: ("gl_FragCoord", "float4"),
    16: ("gl_PointCoord", "float2"),
    17: ("gl_FrontFacing", "bool"),
    18: ("gl_SampleID", "int"),
    19: ("gl_SamplePosition", "float2"),
    23: ("gl_HelperInvocation", "bool"),
    24: ("gl_NumWorkGroups", "uint3"),
    26: ("gl_WorkGroupID", "uint3"),
    27: ("gl_LocalInvocationID", "uint3"),
    28: ("gl_GlobalInvocationID", "uint3"),
    29: ("gl_LocalInvocationIndex", "uint"),
    36: ("gl_SubgroupSize", "uint"),
    38: ("gl_NumSubgroups", "uint"),
    40: ("gl_SubgroupID", "uint"),
    41: ("gl_SubgroupInvocationID", "uint"),
    42: ("gl_VertexIndex", "int"),
    43: ("gl_InstanceIndex", "int"),
    4416: ("gl_SubgroupEqMask", "uint4"),
    4417: ("gl_SubgroupGeMask", "uint4"),
    4418: ("gl_SubgroupGtMask", "uint4"),
    4419: ("gl_SubgroupLeMask", "uint4"),
    4420: ("gl_SubgroupLtMask", "uint4"),
    4424: ("gl_BaseVertex", "int"),
    4425: ("gl_BaseInstance", "int"),
    4426: ("gl_DrawID", "int"),
    4438: ("gl_DeviceIndex", "int"),
    4440: ("gl_ViewIndex", "int"),
    4444: ("gl_ShadingRateEXT", "int"),
    5286: ("gl_BaryCoordEXT", "float3"),
    5287: ("gl_BaryCoordNoPerspEXT", "float3"),
    5319: ("gl_LaunchIDEXT", "uint3"),
    5320: ("gl_LaunchSizeEXT", "uint3"),
    5321: ("gl_WorldRayOriginEXT", "float3"),
    5322: ("gl_WorldRayDirectionEXT", "float3"),
    5323: ("gl_ObjectRayOriginEXT", "float3"),
    5324: ("gl_ObjectRayDirectionEXT", "float3"),
    5325: ("gl_RayTminEXT", "float"),
    5326: ("gl_RayTmaxEXT", "float"),
    5327: ("gl_InstanceCustomIndexEXT", "int"),
    5333: ("gl_HitKindEXT", "uint"),
    5335: ("gl_HitTriangleVertexPositionsEXT", "float3[3]"),
    5351: ("gl_IncomingRayFlagsEXT", "uint"),
    5352: ("gl_GeometryIndexEXT", "int"),
    6021: ("gl_CullMaskEXT", "uint"),
}
_OUTPUTS = {
    1: ("gl_PointSize", "float"),
    9: ("gl_Layer", "int"),
    10: ("gl_ViewportIndex", "int"),
    22: ("gl_FragDepth", "float"),
    4432: ("gl_PrimitiveShadingRateEXT", "int"),
    5014: ("gl_FragStencilRefEXT", "int"),
}
# The names of [[vk::builtin("...")]] and their semantics. The importer reads PSIZE as gl_PointSize.
_NAMED = {
    "BaseInstance": "gl_BaseInstance",
    "BaseVertex": "gl_BaseVertex",
    "DeviceIndex": "gl_DeviceIndex",
    "DrawIndex": "gl_DrawID",
    "HelperInvocation": "gl_HelperInvocation",
    "PointSize": "PSIZE",
}
_CLOCKS = {
    "1": "clockRealtimeEXT",
    "vk::DeviceScope": "clockRealtimeEXT",
    "3": "clockARB",
    "vk::SubgroupScope": "clockARB",
}
_SAME_TYPES = {
    "dword": "uint",
    "uint32_t": "uint",
    "int32_t": "int",
    "float32_t": "float",
}


def _inline_attributes(node):
    return {
        attribute.name: attribute
        for attribute in getattr(node, "attributes", None) or []
        if str(getattr(attribute, "name", "")).startswith("vk::ext_")
        and attribute.name not in _REQUIREMENTS
    }


def is_inline_builtin(node):
    """Whether global ``node`` is a built-in value, so that CrossGL does not declare it."""
    return getattr(node, "inline_builtin", None) is not None


def _number(attribute):
    arguments = list(getattr(attribute, "args", None) or [])
    value = (
        getattr(arguments[0], "value", arguments[0]) if len(arguments) == 1 else None
    )
    try:
        return int(str(value).rstrip("uU"), 0)
    except ValueError:
        return None


def _type(node):
    """The type of ``node`` with its array lengths: ``float3[3]``."""
    name = str(node.vtype).replace("const ", "").strip()
    if name in _SAME_TYPES:
        name = _SAME_TYPES[name]
    sizes = getattr(node, "array_sizes", None) or []
    return name + "".join(f"[{getattr(size, 'value', size)}]" for size in sizes)


def name_builtins(ast, refuse):
    """``(declaration, name)`` for each global of ``ast`` that is a built-in value, with its CrossGL name."""
    found, types = [], {}
    for node in getattr(ast, "global_variables", None) or []:
        attributes = _inline_attributes(node)
        attribute = attributes.pop(_INPUT, None) or attributes.pop(_OUTPUT, None)
        if attributes:
            refuse(f"[[{min(attributes)}]] on '{node.name}' has no form in CrossGL")
            continue
        if attribute is None:
            continue
        number, vtype = _number(attribute), _type(node)
        spelled = f"[[{attribute.name}({number})]] on '{node.name}'"
        table = _INPUTS if attribute.name == _INPUT else _OUTPUTS
        if number not in table:
            refuse(f"{spelled}: CrossGL has no built-in for this number of SPIR-V")
            continue
        name, expected = table[number]
        signless = vtype.replace("uint", "int") == expected.replace("uint", "int")
        if vtype != expected and (table is _OUTPUTS or not signless or "[" in vtype):
            refuse(f"{spelled} of type '{vtype}': CrossGL's {name} is '{expected}'")
        elif types.setdefault(name, vtype) != vtype:
            refuse(
                f"{spelled}: another variable of the program reads {name} as '{types[name]}'"
            )
        else:
            node.inline_builtin = expected
            found.append((node, name))
    return found


def builtin_conversions(ast, map_type):
    """What a read of each built-in is, where the program declares it with another sign: ``uint(gl_DrawID)``."""
    return {
        node.name: f"{map_type(_type(node))}({node.name})"
        for node in getattr(ast, "global_variables", None) or []
        if is_inline_builtin(node) and node.inline_builtin != _type(node)
    }


def place_builtins(ast, refuse):
    """Give the parameters and members of ``ast`` that carry ``[[vk::builtin("...")]]`` the built-in's semantic."""
    owners = [
        *(getattr(ast, "functions", None) or []),
        *(getattr(ast, "structs", None) or []),
    ]
    for owner in owners:
        for field in ("params", "members"):
            for node in getattr(owner, field, None) or []:
                if isinstance(node, VariableNode):
                    _place(node, refuse)


def _place(node, refuse):
    for attribute in getattr(node, "attributes", None) or []:
        if getattr(attribute, "name", None) != "vk::builtin":
            continue
        arguments = list(getattr(attribute, "args", None) or [])
        name = getattr(arguments[0], "value", arguments[0]) if arguments else ""
        name = str(name).strip('"')
        if name in _NAMED:
            node.semantic = _NAMED[name]
        else:
            refuse(f"[[vk::builtin({name})]] on '{node.name}' has no form in CrossGL")


def read_clock(scope, refuse):
    """CrossGL's call for ``vk::ReadClock(scope)``."""
    if scope not in _CLOCKS:
        return refuse(
            f"vk::ReadClock({scope}): CrossGL reads the clock of a device or a subgroup",
            "0",
        )
    return f"{_CLOCKS[scope]}()"
