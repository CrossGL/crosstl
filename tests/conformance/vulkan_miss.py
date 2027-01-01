"""Trace two misses and expose every word returned by the shader records."""

import json

# Each ray starts with the same payload. Neither initial values nor
# launch identifiers depend on the records supplied by the host.
CALLER = """\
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
    payload.color = vec4(-63.0, 32.0, 19.0, -21.0);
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


def stage(directory, runtime, caller, entry, miss, seed, *, vulkan_memory_model=False):
    """Bind the fixed caller and the selected miss entry to two shader records."""
    if runtime.adapter != "vulkan":
        raise ValueError("A miss dispatch requires a Vulkan runtime")
    directory.mkdir(parents=True)
    job = directory / "execute.json"
    job.write_text(
        json.dumps(
            dict(
                operation="execute",
                adapter="vulkan_miss",
                runtime=runtime.id,
                expect=runtime.expect,
                directory=str(directory),
                binary=str(caller),
                miss=str(miss),
                entry=entry,
                seed=seed,
                vulkan_memory_model=vulkan_memory_model,
            )
        )
    )
    return job
