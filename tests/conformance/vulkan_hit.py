"""Observe an intersection or a closest-hit shader with a fixed hit-group partner."""

import json

# Only slot zero can hit the instance. Slot one always runs the miss shader.
CALLER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location=0) rayPayloadEXT Payload payload;
layout(std430, binding=0) buffer Output { uint results[]; };
layout(binding=1) uniform accelerationStructureEXT scene;
void main() {
    uint slot = gl_LaunchIDEXT.x;
    uint mask = slot == 0u ? 0xffu : 0u;
    payload.color = vec4(-13.5, 12.0, 5.5, 9.125);
    traceRayEXT(scene, gl_RayFlagsNoneEXT, mask, 0u, 1u, 0u, vec3(0.0), 0.0,
                vec3(0.0, 0.0, 1.0), 8.0, 0);
    for (uint i = 0u; i < 4u; ++i)
        results[4u * slot + i] = floatBitsToUint(payload.color[i]);
}
"""


# Record both launches independently if the first one unexpectedly misses.
MISS = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location=0) rayPayloadInEXT Payload payload;
layout(std430, binding=2) buffer Log { uint note[]; };
void main() {
    uint slot = gl_LaunchIDEXT.x;
    atomicAdd(note[16], 1u);
    for (uint i = 0u; i < 3u; ++i) {
        note[17u + 6u * slot + i] = gl_LaunchIDEXT[i];
        note[20u + 6u * slot + i] = gl_LaunchSizeEXT[i];
    }
    payload.color = vec4(-17.25, 3.75, 21.625, -1.0);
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
        note[11u + i] = floatBitsToUint(normal[i]);
    }
    note[8] = uint(gl_InstanceCustomIndexEXT);
    note[9] = uint(gl_PrimitiveID);
    note[10] = uint(gl_GeometryIndexEXT);
    note[14] = floatBitsToUint(1.0);
    note[15] = HIT_KIND;
    attributes.normal = normal;
    reportIntersectionEXT(1.0, HIT_KIND);
}
"""


INTERSECTION = _INTERSECTION.replace("HIT_KIND", "29u")
KIND_INTERSECTION = _INTERSECTION.replace("HIT_KIND", "first < 0.0 ? 98u : 29u")


def launch(
    directory,
    runtime,
    caller,
    miss,
    intersection,
    closest,
    entry,
    seed,
    *,
    stage,
    vulkan_memory_model=False,
    ray_query=False,
):
    """Select the intersection (report) or closest-hit (attributes) entry."""
    if runtime.adapter != "vulkan":
        raise ValueError("A procedural hit requires a Vulkan runtime")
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
                "intersection": str(intersection),
                "closest": str(closest),
                "entry": entry,
                "seed": seed,
                "vulkan_memory_model": vulkan_memory_model,
                "ray_query": ray_query,
            }
        )
    )
    return job
