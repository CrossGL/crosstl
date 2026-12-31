"""The Metal declarations that the shaders of a translated ray tracing pipeline share.

Every ray tracing stage that CrossTL writes for Metal prints the same text, so shaders that are translated one by one
fit together in one pipeline. :mod:`.metal_ray_pipeline` explains what the host fills in.
"""

from __future__ import annotations

from .metal_ray_flags import metal_runtime_ray_flag_statements

__all__ = [
    "INTERSECTION_TAGS",
    "NO_SHADER",
    "PIPELINE_STRUCT",
    "STATE_STRUCT",
    "metal_ray_pipeline_support",
]

STATE_STRUCT = "CrossGLRayState"
PIPELINE_STRUCT = "CrossGLRayPipeline"
INTERSECTION_TAGS = "triangle_data, instancing, world_space_data"
# The function index of a shader record without a shader, as Vulkan and Direct3D let a hit group leave one out.
NO_SHADER = 0xFFFFFFFF

_DECLARATIONS = """// The ray tracing pipeline. The host fills one CrossGLRayPipeline argument buffer for each pipeline.
#ifndef CROSSGL_MAX_RAY_PAYLOAD_SIZE
#define CROSSGL_MAX_RAY_PAYLOAD_SIZE 128
#endif

struct CrossGLRayPipeline;

struct CrossGLRayState {
    constant CrossGLRayPipeline* pipeline;
    uint3 launch_id;
    uint3 launch_size;
    float3 origin;
    float3 direction;
    float min_distance;
    float distance;
    uint flags;
    uint mask;
    uint record_offset;
    uint record_stride;
    uint hit_kind;
    uint instance_index;
    uint instance_id;
    uint primitive_index;
    uint geometry_index;
    const device packed_float3* vertex_positions;
    bool reported;
    float4 attributes[2];
    float4x3 object_to_world;
    float4x3 world_to_object;
};

struct CrossGLShaderRecord {
    uint shader;
    constant void* resources;
    constant void* intersection_resources;
    const device void* data;
};

struct CrossGLRayPayload {
    CrossGLRayState state;
    uint4 data[(CROSSGL_MAX_RAY_PAYLOAD_SIZE + 15) / 16];
};

struct CrossGLIntersectionFunctions {
    intersection_function_table<TAGS> functions;
};

struct CrossGLRayPipeline {
    visible_function_table<void(thread void*, thread const CrossGLRayState&, constant CrossGLShaderRecord&)> shaders;
    constant CrossGLIntersectionFunctions* intersection_functions;
    constant uint* instance_record_offsets;
    constant CrossGLShaderRecord* hit_records;
    constant CrossGLShaderRecord* miss_records;
    constant CrossGLShaderRecord* callable_records;
};

struct CrossGLRay {
    float3 Origin;
    float TMin;
    float3 Direction;
    float TMax;

    CrossGLRay(float3 origin, float min_distance, float3 direction, float max_distance)
        : Origin(origin), TMin(min_distance), Direction(direction), TMax(max_distance) {}
};

struct CrossGLAnyHit {
    bool accept [[accept_intersection]];
    bool continue_search [[continue_search]];
};

struct CrossGLReportedHit {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};

"""

_START = """void crossgl_start_rays(thread CrossGLRayState& ray, constant CrossGLRayPipeline& pipeline)
{
    ray.pipeline = &pipeline;
}

"""

_HIT_RECORD = """constant CrossGLShaderRecord& crossgl_hit_record(thread const CrossGLRayState& ray)
{
    constant CrossGLRayPipeline& pipeline = *ray.pipeline;
    return pipeline.hit_records[pipeline.instance_record_offsets[ray.instance_index]
                                + ray.geometry_index * ray.record_stride + ray.record_offset];
}

"""

_ATTRIBUTES = """template <typename Attributes>
Attributes crossgl_hit_attributes(thread const CrossGLRayState& ray)
{
    static_assert(sizeof(Attributes) <= sizeof(ray.attributes), "hit attributes take 32 bytes at most");
    return *reinterpret_cast<thread const Attributes*>(&ray.attributes[0]);
}

"""

_REPORT = """template <typename Attributes>
bool crossgl_report_hit(thread CrossGLRayState& ray, float distance, uint hit_kind, Attributes attributes)
{
    static_assert(sizeof(Attributes) <= sizeof(ray.attributes), "hit attributes take 32 bytes at most");
    if (!(distance >= ray.min_distance && distance <= ray.distance))
        return false;
    ray.distance = distance;
    ray.hit_kind = hit_kind;
    ray.reported = true;
    *reinterpret_cast<thread Attributes*>(&ray.attributes[0]) = attributes;
    return true;
}

CrossGLReportedHit crossgl_reported_hit(ray_data CrossGLRayPayload& payload, thread const CrossGLRayState& ray)
{
    if (ray.reported) {
        payload.state.hit_kind = ray.hit_kind;
        payload.state.attributes[0] = ray.attributes[0];
        payload.state.attributes[1] = ray.attributes[1];
    }
    return {ray.reported, ray.distance};
}

"""

_ANY_HIT = """template <typename Payload>
Payload crossgl_read_payload(ray_data CrossGLRayPayload& payload)
{
    static_assert(sizeof(Payload) <= sizeof(CrossGLRayPayload::data), "raise CROSSGL_MAX_RAY_PAYLOAD_SIZE");
    return *reinterpret_cast<ray_data Payload*>(&payload.data[0]);
}

template <typename Payload>
void crossgl_write_payload(ray_data CrossGLRayPayload& payload, Payload value)
{
    *reinterpret_cast<ray_data Payload*>(&payload.data[0]) = value;
}

"""

_FIND_HIT = """// Sets the state of `carried` to the ray and its hit, and returns 1 for a miss and 2 for a hit.
template <typename Ray, typename Payload>
uint crossgl_find_hit(thread const CrossGLRayState& caller, instance_acceleration_structure scene, uint flags,
                      uint mask, uint record_offset, uint record_stride, Ray description, thread Payload& payload,
                      thread CrossGLRayPayload& carried)
{
    static_assert(sizeof(Payload) <= sizeof(CrossGLRayPayload::data), "raise CROSSGL_MAX_RAY_PAYLOAD_SIZE");
    constant CrossGLRayPipeline& pipeline = *caller.pipeline;
    thread CrossGLRayState& state = carried.state;
    state.pipeline = caller.pipeline;
    state.launch_id = caller.launch_id;
    state.launch_size = caller.launch_size;
    state.origin = description.Origin;
    state.direction = description.Direction;
    state.min_distance = description.TMin;
    state.distance = description.TMax;
    state.flags = flags;
    state.mask = mask & 0xffu;
    state.record_offset = record_offset & 0xfu;
    state.record_stride = record_stride & 0xfu;
    intersector<TAGS> tracer;
FLAGS    ray query(description.Origin, description.Direction, description.TMin, description.TMax);
    typename intersector<TAGS>::result_type hit;
    if (pipeline.intersection_functions != nullptr) {
        *reinterpret_cast<thread Payload*>(&carried.data[0]) = payload;
        hit = tracer.intersect(query, scene, state.mask,
                               pipeline.intersection_functions[state.record_offset].functions, carried);
        payload = *reinterpret_cast<thread Payload*>(&carried.data[0]);
    } else {
        hit = tracer.intersect(query, scene, state.mask);
    }
    if (hit.type == intersection_type::none)
        return 1u;
    state.distance = hit.distance;
    state.instance_index = hit.instance_id;
    state.instance_id = hit.user_instance_id;
    state.primitive_index = hit.primitive_id;
    state.geometry_index = hit.geometry_id;
    state.object_to_world = hit.object_to_world_transform;
    state.world_to_object = hit.world_to_object_transform;
    state.vertex_positions = static_cast<const device packed_float3*>(hit.primitive_data);
    if (hit.type == intersection_type::triangle) {
        state.hit_kind = hit.triangle_front_facing ? 254u : 255u;
        state.attributes[0] = float4(hit.triangle_barycentric_coord, 0.0f, 0.0f);
    }
    return 2u;
}

"""

_TRACE_RAY = """template <typename Ray, typename Payload>
void crossgl_trace_ray(thread const CrossGLRayState& caller, instance_acceleration_structure scene, uint flags,
                       uint mask, uint record_offset, uint record_stride, uint miss_index, Ray description,
                       thread Payload& payload)
{
    constant CrossGLRayPipeline& pipeline = *caller.pipeline;
    CrossGLRayPayload carried = {};
    uint kind = crossgl_find_hit(caller, scene, flags, mask, record_offset, record_stride, description, payload,
                                 carried);
    if (kind == 2u && (flags & 8u) != 0u)
        return;
    constant CrossGLShaderRecord& record = kind == 2u ? crossgl_hit_record(carried.state)
                                                      : pipeline.miss_records[miss_index & 0xffffu];
    if (record.shader != 0xffffffffu)
        pipeline.shaders[record.shader](&payload, carried.state, record);
}

"""

_HIT_OBJECT = """// A hit object: `kind` is 0 for an empty one, 1 for a miss and 2 for a hit, `record` its shader record.
struct CrossGLHitObject {
    CrossGLRayState state;
    uint kind;
    uint record;

    CrossGLHitObject() : state{}, kind(0u), record(0u)
    {
        state.object_to_world = float4x3(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f),
                                         float3(0.0f, 0.0f, 1.0f), float3(0.0f));
        state.world_to_object = state.object_to_world;
    }
};

"""

_EMPTY_HIT = """CrossGLHitObject crossgl_empty_hit()
{
    return CrossGLHitObject();
}

"""

_MAKE_MISS = """template <typename Ray>
CrossGLHitObject crossgl_make_miss(thread const CrossGLRayState& caller, uint flags, uint miss_index, Ray description)
{
    CrossGLHitObject hit;
    hit.state.pipeline = caller.pipeline;
    hit.state.launch_id = caller.launch_id;
    hit.state.launch_size = caller.launch_size;
    hit.state.origin = description.Origin;
    hit.state.direction = description.Direction;
    hit.state.min_distance = description.TMin;
    hit.state.distance = description.TMax;
    hit.state.flags = flags;
    hit.kind = 1u;
    hit.record = miss_index & 0xffffu;
    return hit;
}

"""

_TRACE_HIT = """template <typename Ray, typename Payload>
CrossGLHitObject crossgl_trace_hit(thread const CrossGLRayState& caller, instance_acceleration_structure scene,
                                   uint flags, uint mask, uint record_offset, uint record_stride, uint miss_index,
                                   Ray description, thread Payload& payload)
{
    CrossGLHitObject hit;
    CrossGLRayPayload carried = {};
    carried.state = hit.state;
    hit.kind = crossgl_find_hit(caller, scene, flags, mask, record_offset, record_stride, description, payload,
                                carried);
    hit.state = carried.state;
    hit.record = miss_index & 0xffffu;
    if (hit.kind == 2u)
        hit.record = caller.pipeline->instance_record_offsets[hit.state.instance_index]
            + hit.state.geometry_index * hit.state.record_stride + hit.state.record_offset;
    return hit;
}

"""

_SET_HIT_RECORD = """void crossgl_set_hit_record(thread CrossGLHitObject& hit, uint index)
{
    if (hit.kind != 0u)
        hit.record = index & (hit.kind == 2u ? 0x0fffffffu : 0xffffu);
}

"""

_INVOKE_HIT = """template <typename Payload>
void crossgl_invoke_hit(thread const CrossGLHitObject& hit, thread Payload& payload)
{
    if (hit.kind == 0u)
        return;
    constant CrossGLRayPipeline& pipeline = *hit.state.pipeline;
    constant CrossGLShaderRecord& record = hit.kind == 2u ? pipeline.hit_records[hit.record]
                                                          : pipeline.miss_records[hit.record];
    if (record.shader != 0xffffffffu)
        pipeline.shaders[record.shader](&payload, hit.state, record);
}

"""

_READ_ATTRIBUTES = """template <typename Attributes>
void crossgl_read_attributes(thread const CrossGLHitObject& hit, thread Attributes& attributes)
{
    attributes = crossgl_hit_attributes<Attributes>(hit.state);
}

"""

_CALL = """template <typename Data>
void crossgl_call_shader(thread const CrossGLRayState& ray, uint index, thread Data& data)
{
    constant CrossGLShaderRecord& record = ray.pipeline->callable_records[index];
    if (record.shader != 0xffffffffu)
        ray.pipeline->shaders[record.shader](&data, ray, record);
}

"""


def metal_ray_pipeline_support(helpers) -> str:
    """The shared declarations, with the functions of ``helpers``: names out of trace, call, report, any_hit, ..."""
    flags = "".join(
        f"    {statement};\n"
        for statement in metal_runtime_ray_flag_statements("tracer", "flags")
    )
    code = _DECLARATIONS
    if "start" in helpers:
        code += _START
    if {"trace_ray", "record"} & set(helpers):
        code += _HIT_RECORD
    for helper, text in (
        ("attributes", _ATTRIBUTES),
        ("report", _REPORT),
        ("any_hit", _ANY_HIT),
        ("hit_object", _HIT_OBJECT),
        ("empty_hit", _EMPTY_HIT),
        ("find_hit", _FIND_HIT),
        ("trace_ray", _TRACE_RAY),
        ("trace_hit", _TRACE_HIT),
        ("make_miss", _MAKE_MISS),
        ("set_hit_record", _SET_HIT_RECORD),
        ("invoke_hit", _INVOKE_HIT),
        ("read_attributes", _READ_ATTRIBUTES),
        ("call", _CALL),
    ):
        if helper in helpers:
            code += text
    return code.replace("TAGS", INTERSECTION_TAGS).replace("FLAGS", flags)
