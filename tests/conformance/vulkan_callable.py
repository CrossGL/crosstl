"""A fixed Vulkan callable that records its inbound data and supplies an independent reply."""

import json

# The ray generation stage owns only binding zero. A second call must not
# overwrite the first evidence, and further calls must stay inside the log.
SHADER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct CallData { vec4 color; };
layout(location = 0) callableDataInEXT CallData data;
layout(std430, binding = 1) buffer Trace { uint logWords[]; };
void main() {
    uint slot = atomicAdd(logWords[1], 1u);
    uint base = 2u + slot * 14u;
    if (slot < 2u) {
        for (uint k=0u; k<3u; k++) {
            logWords[base+k] = gl_LaunchIDEXT[k];
            logWords[base+3u+k] = gl_LaunchSizeEXT[k];
        }
        for (uint k=0u; k<4u; k++) logWords[base+6u+k] = floatBitsToUint(data.color[k]);
    }
    data.color = vec4(uintBitsToFloat(logWords[0]), -12.5, 6.75, 2.5);
    if (slot < 2u) {
        for (uint k=0u; k<4u; k++) logWords[base+10u+k] = floatBitsToUint(data.color[k]);
    }
}
"""


# To probe a callable entry directly, a fixed ray generator supplies an
# argument unlike the expected constant return in every component.
_CALLER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct CallData { vec4 color; };
layout(location = 0) callableDataEXT CallData data;
layout(std430, binding = 0) buffer Output { uint outp[]; };
void main() {
    data.color = vec4(INPUT);
    outp[4] = floatBitsToUint(data.color.x);
    outp[5] = floatBitsToUint(data.color.w);
    executeCallableEXT(0u, 0);
    for (uint k = 0u; k < 4u; ++k) outp[k] = floatBitsToUint(data.color[k]);
}
"""
CALLERS = (
    _CALLER.replace("INPUT", "9.25, -7.5, 6.75, -19.0"),
    _CALLER.replace("INPUT", "-5.0, 3.25, -12.5, 4.875"),
)


def stage(
    directory,
    runtime,
    caller,
    entry,
    callee,
    seed,
    *,
    vulkan_memory_model=False,
    callee_entry=False,
):
    """Bind two validated modules. The named entry defaults to the caller."""
    if runtime.adapter != "vulkan":
        raise ValueError("A callable dispatch requires a Vulkan runtime")
    directory.mkdir(parents=True)
    job = directory / "execute.json"
    job.write_text(
        json.dumps(
            dict(
                operation="execute",
                adapter="vulkan_callable",
                runtime=runtime.id,
                expect=runtime.expect,
                directory=str(directory),
                binary=str(caller),
                callable=str(callee),
                entry=entry,
                seed=seed,
                vulkan_memory_model=vulkan_memory_model,
                callee_entry=callee_entry,
            )
        )
    )
    return job
