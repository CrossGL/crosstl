// One ray tracing pipeline with every stage. host.cpp holds the same shaders in C++ as the reference.
struct Payload { float3 color; float distance; uint depth; uint any_hits; };
struct SphereHit { float3 normal; uint which; };
struct CallData { float3 value; uint kind; };
struct SkyRecord { float3 tint; float scale; };

RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
StructuredBuffer<float4> spheres : register(t1);
StructuredBuffer<float4> colors : register(t2);
cbuffer Camera : register(b0) {
    float4 origin;
    float4 forward;
    uint flags;
    uint mask;
    uint miss_index;
    uint record_offset;
};
[[vk::shader_record_ext]] ConstantBuffer<SkyRecord> sky;

float3 shade(uint i, float2 b) { return colors[i].xyz * (1 - b.x - b.y); }

[shader("raygeneration")]
void RayGeneration()
{
    uint3 id = DispatchRaysIndex();
    uint3 size = DispatchRaysDimensions();
    float2 uv = (float2(id.xy) + 0.5) / float2(size.xy) * 2 - 1;
    RayDesc description;
    description.Origin = origin.xyz;
    description.Direction = normalize(forward.xyz + float3(uv, 0));
    description.TMin = 0.001;
    description.TMax = 1000.0;
    Payload p = { float3(0, 0, 0), 0, 0, 0 };
    TraceRay(scene, flags, mask, record_offset, 2, miss_index, description, p);
    CallData c = { p.color, 1 };
    CallShader(0, c);
    result[id.y * size.x + id.x] = float4(c.value, p.distance + 1000.0 * p.any_hits);
}

[shader("miss")]
void Sky(inout Payload p)
{
    p.color = sky.tint * sky.scale * WorldRayDirection().z;
    p.distance = -1 - float(p.depth);
}

[shader("miss")]
void Nothing(inout Payload p)
{
    p.color = float3(1, 1, 1);
    p.distance = RayTCurrent();
}

[shader("closesthit")]
void TriangleShade(inout Payload p, in BuiltInTriangleIntersectionAttributes a)
{
    p.color = shade(PrimitiveIndex() + 10 * InstanceID() + 100 * GeometryIndex(), a.barycentrics)
        + float3(HitKind(), InstanceIndex(), RayTMin()) + TriangleObjectPositions().p1 * 0.25;
    p.distance = RayTCurrent();
    if (p.depth < 1) {
        Payload q = { float3(0, 0, 0), 0, p.depth + 1, 0 };
        RayDesc description;
        description.Origin = mul(ObjectToWorld3x4(), float4(ObjectRayOrigin() + ObjectRayDirection() * RayTCurrent(), 1));
        description.Direction = reflect(WorldRayDirection(), float3(0, 1, 0));
        description.TMin = 0.01;
        description.TMax = 50;
        TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, 0, 2, 0, description, q);
        p.color += q.color * 0.125;
        p.distance += q.distance * 0.0625;
    }
}

[shader("closesthit")]
void SphereShade(inout Payload p, in SphereHit a)
{
    p.color = a.normal * colors[a.which].xyz + mul(float4(WorldRayOrigin(), 1), WorldToObject4x3());
    p.distance = RayTCurrent() + HitKind();
}

[shader("anyhit")]
void Holes(inout Payload p, in BuiltInTriangleIntersectionAttributes a)
{
    p.any_hits++;
    if (a.barycentrics.x > 0.5)
        IgnoreHit();
    if (colors[PrimitiveIndex()].w > 0.9)
        AcceptHitAndEndSearch();
}

[shader("intersection")]
void SphereTest()
{
    float4 s = spheres[PrimitiveIndex()];
    float3 o = ObjectRayOrigin() - s.xyz;
    float3 d = ObjectRayDirection();
    float a = dot(d, d), b = dot(o, d), c = dot(o, o) - s.w * s.w;
    float discriminant = b * b - a * c;
    if (discriminant < 0)
        return;
    SphereHit h;
    float t = (-b - sqrt(discriminant)) / a;
    h.normal = o + t * d;
    h.which = PrimitiveIndex();
    if (!ReportHit(t, 3, h)) {
        t = (-b + sqrt(discriminant)) / a;
        h.normal = o + t * d;
        ReportHit(t, 5, h);
    }
}

[shader("callable")]
void Tone(inout CallData c) { c.value = c.value / (1 + float(c.kind)); }
