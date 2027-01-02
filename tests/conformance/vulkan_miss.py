"""Trace a ray against an inactive instance to observe a miss stage or its caller."""

import json

# The shader-record test starts both rays with the same payload. The plain
# miss test varies all four incoming components across the two slots.
_CALLER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadEXT Payload payload;
layout(std430, binding = 0) buffer Output { uint outp[]; };
layout(binding = 1) uniform accelerationStructureEXT scene;
layout(std430, binding = 2) buffer Log { uint note[]; };
void main() {
    uint slot = gl_LaunchIDEXT.x, base = 2u + slot * 14u;
    atomicAdd(note[1], 1u);
INITIALIZE
    for (uint i = 0u; i < 3u; ++i) {
        note[base + i] = gl_LaunchIDEXT[i];
        note[base + 3u + i] = gl_LaunchSizeEXT[i];
    }
    for (uint i = 0u; i < 4u; ++i) note[base + 6u + i] = floatBitsToUint(payload.color[i]);
    traceRayEXT(scene, gl_RayFlagsNoneEXT, 0xff, 0u, 1u, slot,
                vec3(0.0), 0.0, vec3(0.0, 0.0, 1.0), 100.0, 0);
    for (uint i = 0u; i < 4u; ++i) {
        uint word = floatBitsToUint(payload.color[i]);
        note[base + 10u + i] = word;
        outp[4u * slot + i] = word;
    }
}

"""
CALLER = _CALLER.replace(
    "INITIALIZE", "    payload.color = vec4(-63.0, 32.0, 19.0, -21.0);"
)
PLAIN_CALLER = _CALLER.replace(
    "INITIALIZE",
    """\
    float x = uintBitsToFloat(note[0]);
    payload.color = slot == 0u ? vec4(x, -7.5, 6.75, -19.0)
                               : vec4(3.25, x, -12.5, 4.875);""",
)


# For a payload probe the shader under test is the caller. Only the
# fixed miss stage can write the trace. Keep the first invocation intact
# if the caller repeats a trace, and count all invocations.
OBSERVER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadInEXT Payload payload;
layout(std430, binding = 2) buffer Log { uint note[]; };
void main() {
    if (atomicAdd(note[1], 1u) != 0u) return;
    for (uint i = 0u; i < 3u; ++i) {
        note[2u + i] = gl_LaunchIDEXT[i];
        note[5u + i] = gl_LaunchSizeEXT[i];
        note[16u + i] = floatBitsToUint(gl_WorldRayOriginEXT[i]);
        note[19u + i] = floatBitsToUint(gl_WorldRayDirectionEXT[i]);
    }
    note[22] = floatBitsToUint(gl_RayTminEXT);
    note[23] = floatBitsToUint(gl_RayTmaxEXT);
    note[24] = gl_IncomingRayFlagsEXT;
    for (uint i = 0u; i < 4u; ++i) note[8u + i] = floatBitsToUint(payload.color[i]);
    payload.color = vec4(uintBitsToFloat(note[0]), -12.5, 6.75, 2.5);
    for (uint i = 0u; i < 4u; ++i) note[12u + i] = floatBitsToUint(payload.color[i]);
}
"""


def stage(directory, runtime, caller, entry, miss, seed, *, vulkan_memory_model=False):
    """Bind the fixed caller and the selected miss entry to two shader records."""
    return _launch(
        "miss", directory, runtime, caller, entry, miss, seed, vulkan_memory_model
    )


def payload(
    directory,
    runtime,
    caller,
    entry,
    miss,
    seed,
    *,
    vulkan_memory_model=False,
    scene_first=False,
    ray_query=False,
):
    """Observe the launch from the selected ray generator with a fixed miss stage."""
    return _launch(
        "payload",
        directory,
        runtime,
        caller,
        entry,
        miss,
        seed,
        vulkan_memory_model,
        scene_first=scene_first,
        ray_query=ray_query,
    )


def _launch(
    route, directory, runtime, caller, entry, miss, seed, vulkan_memory_model, **options
):
    if runtime.adapter != "vulkan":
        raise ValueError("A miss dispatch requires a Vulkan runtime")
    directory.mkdir(parents=True)
    job = directory / "execute.json"
    job.write_text(
        json.dumps(
            {
                "operation": "execute",
                "adapter": f"vulkan_{route}",
                "runtime": runtime.id,
                "expect": runtime.expect,
                "directory": str(directory),
                "binary": str(caller),
                "miss": str(miss),
                "entry": entry,
                "seed": seed,
                "vulkan_memory_model": vulkan_memory_model,
                **options,
            }
        )
    )
    return job
