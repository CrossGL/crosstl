"""Semantics of ray payloads and hit attributes, which mean nothing.

Unreal declares ``struct FRayIntersectionAttributes { float2 Barycentrics : SV_Barycentrics; }``. The parameters of ray
tracing entry points are passed by position (DirectX Raytracing specification, "Subtype and usage qualifiers"), and DXC
ignores a semantic on a member of their structures. CrossGL would read it as the built-in input of a pixel shader.
"""

import re

from .DirectxAst import StructNode

# Payload access qualifiers (shader model 6.7) stand where a semantic does: ``uint depth : read(caller)``.
_ACCESS_QUALIFIER = re.compile(r"\b(read|write)\s*\(")
_RAY_STAGES = frozenset(
    {
        "ray_generation",
        "ray_intersection",
        "ray_closest_hit",
        "ray_any_hit",
        "ray_miss",
        "ray_callable",
    }
)


def drop_ray_interface_semantics(parser, functions, structs):
    """Remove the semantics of the structures that only ray tracing entry points take."""
    by_name = {
        struct.name: struct
        for struct in structs
        if isinstance(struct, StructNode) and getattr(struct, "name", None)
    }
    passed, raster = set(), set()
    for function in functions:
        stage = getattr(function, "qualifier", None)
        if not stage:
            continue
        types = [
            getattr(parameter, "vtype", None) for parameter in function.params or []
        ]
        if stage in _RAY_STAGES:
            _add_structures(parser, types, by_name, passed)
        else:
            _add_structures(parser, [*types, function.return_type], by_name, raster)
    for name in passed - raster:
        for member in by_name[name].members or []:
            semantic = getattr(member, "semantic", None)
            if semantic and not _ACCESS_QUALIFIER.search(str(semantic)):
                member.semantic = None


def _add_structures(parser, types, by_name, found):
    """Add the names of the structures in ``types``, with those of their members, to ``found``."""
    waiting = list(types)
    while waiting:
        name = parser.struct_type_base_name(waiting.pop())
        if name not in by_name or name in found:
            continue
        found.add(name)
        waiting.extend(
            getattr(member, "vtype", None) for member in by_name[name].members or []
        )
