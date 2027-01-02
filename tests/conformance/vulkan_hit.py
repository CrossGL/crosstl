"""Observe one procedural or triangle hit shader with a fixed partner."""

import json

# Only slot zero can hit the instance. Slot one always runs the miss shader.
_CALLER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location=0) rayPayloadEXT Payload payload;
layout(std430, binding=0) buffer Output { uint results[]; };
layout(binding=1) uniform accelerationStructureEXT scene;
void main() {
    RAY_SLOT
    uint mask = slot == 0u ? 0xffu : 0u;
    payload.color = vec4(-13.5, 12.0, 5.5, 9.125);
    traceRayEXT(scene, RAY_FLAGS, mask, 0u, 1u, 0u, vec3(RAY_ORIGIN), RAY_MIN,
                vec3(RAY_DIRECTION), 8.0, 0);
    for (uint i = 0u; i < 4u; ++i)
        results[4u * slot + i] = floatBitsToUint(payload.color[i]);
}
"""


def _caller(
    start="0.0",
    origin="0.0",
    direction="0.0, 0.0, 1.0",
    flags="gl_RayFlagsNoneEXT",
    point=None,
):
    slot = "uint slot = gl_LaunchIDEXT.x;"
    if point is not None:
        slot = (
            f"if (gl_LaunchIDEXT != uvec3({point}) && gl_LaunchIDEXT != uvec3(1, 0, 0)) return;\n"
            "    uint slot = uint(gl_LaunchIDEXT.x == 1u);"
        )
    return (
        _CALLER.replace("RAY_SLOT", slot)
        .replace("RAY_MIN", start)
        .replace("RAY_ORIGIN", origin)
        .replace("RAY_DIRECTION", direction)
        .replace("RAY_FLAGS", flags)
    )


CALLER = _caller()
# Shoot through opposite faces of the unit right triangle at z = 1.
TRIANGLE_CALLERS = (
    _caller(start="0.125", origin="0.125, 0.375, 0.0"),
    _caller(start="0.25", origin="0.625, 0.0625, 2.5", direction="0.0, 0.0, -1.0"),
)
# Only the selected coordinate and the masked ray at (1, 0, 0) write a reply.
GRID_CALLERS = (_caller(point="2, 5, 1"), _caller(point="6, 3, 4"))
# The triangle culling bits distinguish the masks without culling the procedural box.
FLAG_CALLERS = (
    _caller(flags="gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT"),
    _caller(
        flags="gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullFrontFacingTrianglesEXT"
    ),
)
DISTANCE_CALLERS = (_caller("0.375"), _caller("0.125"))
# Both rays enter the box before t=1 and leave after it. All twelve
# components differ and neither direction has unit length.
VECTOR_CALLERS = (
    _caller(origin="0.125, -0.25, 0.0625", direction="0.1875, 0.3125, 0.875"),
    _caller(origin="-0.3125, 0.375, -0.1875", direction="0.25, -0.4375, 1.125"),
)


# Record both launches independently if the first one unexpectedly misses.
_MISS = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location=0) rayPayloadInEXT Payload payload;
layout(std430, binding=2) buffer Log { uint note[]; };
void main() {
    uint slot = MISS_SLOT;
    atomicAdd(note[16], 1u);
    for (uint i = 0u; i < 3u; ++i) {
        note[17u + 6u * slot + i] = gl_LaunchIDEXT[i];
        note[20u + 6u * slot + i] = gl_LaunchSizeEXT[i];
    }
    payload.color = vec4(-17.25, 3.75, 21.625, -1.0);
}
"""


MISS = _MISS.replace("MISS_SLOT", "gl_LaunchIDEXT.x")
# If the intended hit misses, keep its log in slot zero even for x > 1.
GRID_MISS = _MISS.replace("MISS_SLOT", "uint(gl_LaunchIDEXT.x == 1u)")


# Compile this observer as the other hit stage. It has no access to the payload.
TRIANGLE_OBSERVER = """\
#version 460
#extension GL_EXT_ray_tracing : require
hitAttributeEXT vec2 point;
layout(std430, binding=2) buffer Log { uint note[]; };
void main() {
    if (atomicAdd(note[1], 1u) != 0u) return;
    for (uint i = 0u; i < 3u; ++i) {
        note[2u + i] = gl_LaunchIDEXT[i];
        note[5u + i] = gl_LaunchSizeEXT[i];
    }
    note[8] = uint(gl_InstanceCustomIndexEXT);
    note[9] = uint(gl_PrimitiveID);
    note[10] = uint(gl_GeometryIndexEXT);
    note[11] = floatBitsToUint(point.x);
    note[12] = floatBitsToUint(point.y);
    note[13] = floatBitsToUint(gl_RayTminEXT);
    note[14] = floatBitsToUint(gl_HitTEXT);
    note[15] = gl_HitKindEXT;
}
"""


# Distance and kind reach this observer even when the returned normal is unchanged.
CLOSEST = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Attributes { vec3 normal; };
hitAttributeEXT Attributes attributes;
struct Payload { vec4 color; };
layout(location=0) rayPayloadInEXT Payload payload;
layout(std430, binding=2) buffer Log { uint note[]; };
void main() {
    atomicAdd(note[1], 1u);
    for (uint i = 0u; i < 3u; ++i) {
        note[2u + i] = gl_LaunchIDEXT[i];
        note[5u + i] = gl_LaunchSizeEXT[i];
        note[11u + i] = floatBitsToUint(attributes.normal[i]);
    }
    note[8] = uint(gl_InstanceCustomIndexEXT);
    note[9] = uint(gl_PrimitiveID);
    note[10] = uint(gl_GeometryIndexEXT);
    note[14] = floatBitsToUint(gl_HitTEXT);
    note[15] = gl_HitKindEXT;
    payload.color = vec4(attributes.normal, uintBitsToFloat(note[0]));
}
"""


# Distinct components and signs make a swizzle or a constant closest-hit result visible.
_INTERSECTION = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Attributes { vec3 normal; };
hitAttributeEXT Attributes attributes;
layout(std430, binding=2) buffer Log { uint note[]; };
void main() {
    if (atomicAdd(note[1], 1u) != 0u) return;
    float first = uintBitsToFloat(note[0]);
    vec3 normal = vec3(first, first < 0.0 ? 12.5 : -12.5, first < 0.0 ? -6.75 : 6.75);
    for (uint i = 0u; i < 3u; ++i) {
        note[2u + i] = gl_LaunchIDEXT[i];
        note[5u + i] = gl_LaunchSizeEXT[i];
        note[11u + i] = floatBitsToUint(HIT_VECTOR[i]);
    }
    note[8] = uint(gl_InstanceCustomIndexEXT);
    note[9] = uint(gl_PrimitiveID);
    note[10] = uint(gl_GeometryIndexEXT);
    note[14] = floatBitsToUint(HIT_DISTANCE);
    note[15] = HIT_DETAIL;
    attributes.normal = normal;
    reportIntersectionEXT(HIT_DISTANCE, HIT_KIND);
}
"""


def _intersection(kind="29u", distance="1.0", detail=None, vector="normal"):
    return (
        _INTERSECTION.replace("HIT_KIND", kind)
        .replace("HIT_DISTANCE", distance)
        .replace("HIT_DETAIL", detail or kind)
        .replace("HIT_VECTOR", vector)
    )


INTERSECTION = _intersection()
FLAG_INTERSECTION = _intersection(detail="gl_IncomingRayFlagsEXT")
# The observer already records the custom index, primitive and geometry.
INDEX_INTERSECTION = _intersection(detail="uint(gl_InstanceID)")
KIND_INTERSECTION = _intersection(kind="first < 0.0 ? 98u : 29u")
# The ray starts before the box and reports a hit safely inside [0.5, 1.5].
# Record the incoming minimum separately from the reported distance.
DISTANCE_INTERSECTION = _intersection(
    distance="first < 0.0 ? 1.375 : 0.625", detail="floatBitsToUint(gl_RayTminEXT)"
)
VECTOR_INTERSECTIONS = {
    "origin": _intersection(vector="gl_WorldRayOriginEXT"),
    "direction": _intersection(vector="gl_WorldRayDirectionEXT"),
    "object-origin": _intersection(vector="gl_ObjectRayOriginEXT"),
    "object-direction": _intersection(vector="gl_ObjectRayDirectionEXT"),
}


def launch(
    directory,
    runtime,
    caller,
    miss,
    candidate,
    closest,
    entry,
    seed,
    *,
    stage,
    vulkan_memory_model=False,
    ray_query=False,
    reflected=False,
    indexed=False,
    grid=False,
):
    """Pair an intersection or any-hit module with a closest-hit module."""
    if runtime.adapter != "vulkan":
        raise ValueError("A hit group requires a Vulkan runtime")
    if stage in ("any", "closest"):
        if any(flag is not False for flag in (reflected, indexed, grid, ray_query)):
            raise ValueError("Triangle stages require the fixed triangle scene")
        scene = {"any_hit": str(candidate)}
    else:
        scene = {
            "intersection": str(candidate),
            "ray_query": ray_query,
            "reflected": reflected,
            "indexed": indexed,
            "grid": grid,
        }
    directory.mkdir(parents=True)
    job = directory / "execute.json"
    job.write_text(
        json.dumps(
            {
                "operation": "execute",
                "adapter": "vulkan_hit",
                "runtime": runtime.id,
                "expect": runtime.expect,
                "directory": str(directory),
                "stage": stage,
                "binary": str(caller),
                "miss": str(miss),
                **scene,
                "closest": str(closest),
                "entry": entry,
                "seed": seed,
                "vulkan_memory_model": vulkan_memory_model,
            }
        )
    )
    return job
