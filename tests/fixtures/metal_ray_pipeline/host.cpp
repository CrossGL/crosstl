// The host of one ray tracing pipeline: it fills CrossGLRayPipeline as crosstl/translator/codegen/metal_ray_pipeline.py
// describes, dispatches the ray generation kernel for random scenes, and compares each pixel with a tracer that follows
// the DirectX Raytracing specification.
//
// The test puts the translated shaders before this file, each in the namespace that its entry point names below, and
// defines FILL_RESOURCES, DISPATCH and the entry points.
using namespace metal::raytracing;

static std::mt19937 generator(7);
static float random_between(float low, float high) {
    return low + (high - low) * float(generator() >> 8) / float(1 << 24);
}
static float3 random_point(float x, float y, float z) {
    float a = random_between(-x, x), b = random_between(-y, y), c = random_between(-z, z);
    return float3{a, b, c};
}

static float4x3 inverse(const float4x3& m) {
    float3 a = m.columns[0], b = m.columns[1], c = m.columns[2], t = m.columns[3];
    float determinant = dot(a, cross(b, c));
    float3 x = cross(b, c) / determinant, y = cross(c, a) / determinant, z = cross(a, b) / determinant;
    float4x3 result;
    for (int i = 0; i < 3; ++i)
        result.columns[i] = float3{x[i], y[i], z[i]};
    result.columns[3] = float3{-dot(x, t), -dot(y, t), -dot(z, t)};
    return result;
}
static float3 transform(const float4x3& m, float3 p, float w) { return m * float4{p.x, p.y, p.z, w}; }

// The address of a buffer, whatever type a shader reads it as.
struct Buffer {
    void* bytes;
    template <class T> operator T*() const { return static_cast<T*>(bytes); }
    template <class T> operator T&() const { return *static_cast<T*>(bytes); }
};

struct CameraData {
    float4 origin, forward;
    uint flags, mask, miss_index, record_offset;
};
enum ClosestHit { NONE, TRIANGLE, SPHERE };
struct HitGroup {
    ClosestHit closest;
    bool any_hit;
};

static std::vector<Instance> scene;
static std::vector<float4> spheres, colors, result(64);
static std::vector<uint> record_offsets;
static std::vector<HitGroup> groups;
static CameraData camera;
// The shader record of the first miss shader: a tint and its scale.
static float4 sky_record = {0.125f, 0.25f, 0.375f, 2};

struct ReferencePayload {
    float3 color;
    float distance;
    uint depth, any_hits;
};

// TraceRay with the shaders of pipeline.hlsl, written out.
static void trace(uint flags, uint mask, uint offset, uint miss_index, float3 origin, float3 direction, float low,
                  float high, ReferencePayload& p) {
    float closest = high;
    bool found = false, ended = false;
    Candidate hit{};
    float3 normal{};
    uint kind = 0, sphere = 0;
    bool on_box = false;
    for (uint i = 0; i < scene.size() && !ended; ++i) {
        const Instance& instance = scene[i];
        if (!(instance.mask & mask & 255))
            continue;
        float3 o = transform(instance.world_to_object, origin, 1), d = transform(instance.world_to_object, direction, 0);
        for (uint g = 0; g < instance.geometries.size() && !ended; ++g) {
            const Geometry& geometry = instance.geometries[g];
            const HitGroup& group = groups[record_offsets[i] + 2 * g + offset];
            bool opaque = flags & 1 ? true : flags & 2 ? false : geometry.opaque;
            if (((flags & 64) && opaque) || ((flags & 128) && !opaque) || ((flags & 256) && !geometry.boxes) ||
                ((flags & 512) && geometry.boxes))
                continue;
            for (uint q = 0; q < geometry.primitives.size() && !ended; ++q) {
                Candidate candidate{};
                candidate.instance = i, candidate.geometry = g, candidate.primitive = q;
                if (geometry.boxes) {
                    if (!hits_box(geometry.primitives[q], o, d, low, closest))
                        continue;
                    float3 c = o - spheres[q].xyz;
                    float a = dot(d, d), b = dot(c, d), e = dot(c, c) - spheres[q].w * spheres[q].w;
                    float discriminant = b * b - a * e;
                    if (discriminant < 0)
                        continue;
                    float near = (-b - std::sqrt(discriminant)) / a, far = (-b + std::sqrt(discriminant)) / a;
                    bool first = near >= low && near <= closest;
                    if (!first && !(far >= low && far <= closest))
                        continue;
                    candidate.distance = first ? near : far;
                    kind = first ? 3 : 5;
                    normal = c + candidate.distance * d;
                    sphere = q;
                } else {
                    if (!hits_triangle(geometry.primitives[q], o, d, candidate) || candidate.distance <= low ||
                        candidate.distance >= closest || ((flags & 16) && !candidate.front_facing) ||
                        ((flags & 32) && candidate.front_facing))
                        continue;
                    if (!opaque && group.any_hit) {
                        p.any_hits++;
                        if (candidate.barycentrics.x > 0.5f)
                            continue;
                        ended = colors[q].w > 0.9f;
                    }
                    kind = candidate.front_facing ? 254 : 255;
                }
                found = true;
                on_box = geometry.boxes;
                closest = candidate.distance;
                hit = candidate;
                ended = ended || (flags & 4);
            }
        }
    }
    if (!found) {
        p.color = miss_index == 0 ? sky_record.xyz * sky_record.w * direction.z : float3{1, 1, 1};
        p.distance = miss_index == 0 ? -1 - float(p.depth) : high;
        return;
    }
    const Instance& instance = scene[hit.instance];
    ClosestHit shader = groups[record_offsets[hit.instance] + 2 * hit.geometry + offset].closest;
    if ((flags & 8) || shader == NONE)
        return;
    if (shader == SPHERE) {
        p.color = normal * colors[sphere].xyz + transform(instance.world_to_object, origin, 1);
        p.distance = closest + kind;
        return;
    }
    float weight = 1 - hit.barycentrics.x - hit.barycentrics.y;
    p.color = colors[hit.primitive + 10 * instance.user_id + 100 * hit.geometry].xyz * weight +
              float3{float(kind), float(hit.instance), low} +
              instance.geometries[hit.geometry].primitives[hit.primitive].b * 0.25f;
    p.distance = closest;
    if (p.depth < 1) {
        ReferencePayload reflected{{0, 0, 0}, 0, p.depth + 1, 0};
        trace(1, 255, 0, 0, origin + direction * closest, reflect(direction, float3{0, 1, 0}), 0.01f, 50, reflected);
        p.color += reflected.color * 0.125f;
        p.distance += reflected.distance * 0.0625f;
    }
}

static Instance random_instance() {
    Instance instance;
    float scale = random_between(0.5f, 1.5f), angle = random_between(0, 6);
    float3 z = random_point(0, 1, 0.3f);
    instance.object_to_world.columns[0] = float3{scale * std::cos(angle), 0, -scale * std::sin(angle)};
    instance.object_to_world.columns[1] = float3{0, 1 + z.y / 2, z.z};
    instance.object_to_world.columns[2] = float3{scale * std::sin(angle), 0, scale * std::cos(angle)};
    instance.object_to_world.columns[3] = random_point(2, 1, 2) + float3{0, 0, 5};
    instance.world_to_object = inverse(instance.object_to_world);
    instance.user_id = uint(random_between(0, 9));
    instance.mask = uint(random_between(1, 255));
    for (uint g = 0; g < 2; ++g) {
        Geometry geometry{random_between(0, 1) < 0.5f, random_between(0, 1) < 0.5f, g, {}};
        for (uint q = 0; q < 8; ++q) {
            float3 a = random_point(2, 2, 1), b = random_point(2, 2, 1), c = random_point(2, 2, 1);
            if (geometry.boxes)
                geometry.primitives.push_back({spheres[q].xyz - spheres[q].w, spheres[q].xyz + spheres[q].w, {}});
            else
                geometry.primitives.push_back({a, a + b, a + c});
        }
        instance.geometries.push_back(geometry);
    }
    return instance;
}

typedef raygen::CrossGLShaderRecord Record;
typedef raygen::CrossGLRayState State;
typedef void Shader(void*, const State&, const Record&);
static const uint NO_SHADER = 0xffffffff;

static Record record(uint shader, const void* resources, const void* intersection_resources = nullptr) {
    Record result{};
    result.shader = shader;
    result.resources = resources;
    result.intersection_resources = intersection_resources;
    return result;
}

template <class Payload> static Payload& payload(const Candidate& c) { return *static_cast<Payload*>(c.payload); }
static Decision run_any_hit(const Candidate& c) {
    auto r = ANY_HIT(c.distance, c.barycentrics, c.front_facing, c.instance, c.user_id, c.primitive, c.geometry,
                     c.object_to_world, c.world_to_object, payload<any_hit::CrossGLRayPayload>(c));
    return {r.accept, r.continue_search, 0};
}
static Decision run_intersection(const Candidate& c) {
    auto r = INTERSECTION(c.max_distance, c.instance, c.user_id, c.primitive, c.geometry, c.object_to_world,
                          c.world_to_object, payload<intersection::CrossGLRayPayload>(c));
    return {r.accept, true, r.distance};
}

int main() {
    const uint all_flags[] = {0, 0, 0, 1, 2, 4, 5, 8, 12, 16, 18, 32, 64, 128, 256, 512};
    int wrong = 0, pixels = 0, hits = 0, any_hits = 0;
    for (int round = 0; round < 200; ++round) {
        spheres.clear(), scene.clear(), groups.clear(), record_offsets.clear();
        colors.assign(200, float4{});
        for (float4& color : colors)
            color = float4{random_between(0, 1), random_between(0, 1), random_between(0, 1), random_between(0, 1)};
        for (int i = 0; i < 8; ++i) {
            float3 center = random_point(1, 1, 1);
            spheres.push_back(float4{center.x, center.y, center.z, random_between(0.2f, 0.8f)});
        }
        camera.origin = vector_of<float4>(random_point(1, 1, 1), 0.0f);
        camera.forward = float4{0, 0, 1, 0};
        camera.flags = all_flags[generator() % 16];
        camera.mask = uint(random_between(1, 400));
        camera.miss_index = generator() % 2;
        camera.record_offset = generator() % 2;
        FILL_RESOURCES

        // Two geometries for each instance and two ray types for each geometry.
        std::vector<Record> hit_records;
        IntersectionFunctions tables[2];
        for (int i = 0, count = 2 + generator() % 4; i < count; ++i) {
            scene.push_back(random_instance());
            scene.back().function_offset = 2 * i;
            record_offsets.push_back(uint(hit_records.size()));
            for (int slot = 0; slot < 4; ++slot) {
                bool boxes = scene.back().geometries[slot / 2].boxes;
                HitGroup group{boxes ? SPHERE : TRIANGLE, !boxes && random_between(0, 1) < 0.7f};
                if (random_between(0, 1) < 0.1f)
                    group.closest = NONE;
                groups.push_back(group);
                hit_records.push_back(group.closest == NONE     ? record(NO_SHADER, nullptr)
                                      : group.closest == SPHERE ? record(3, &sphere_hit_resources)
                                                                : record(2, &triangle_hit_resources));
                hit_records.back().intersection_resources =
                    boxes ? static_cast<const void*>(&intersection_resources) : &any_hit_resources;
                if (boxes)
                    tables[slot % 2].push_back(run_intersection);
                else if (group.any_hit)
                    tables[slot % 2].push_back(run_any_hit);
                else
                    tables[slot % 2].push_back(nullptr);
            }
        }
        Shader* shaders[] = {(Shader*)SKY, (Shader*)NOTHING, (Shader*)TRIANGLE_HIT, (Shader*)SPHERE_HIT,
                             (Shader*)CALLABLE};
        Record miss_records[] = {record(0, &sky_resources), record(1, &nothing_resources)};
        miss_records[0].data = &sky_record;
        Record callable_records[] = {record(4, &callable_resources)};
        raygen::CrossGLIntersectionFunctions intersection_functions[2];
        intersection_functions[0].functions.functions = &tables[0];
        intersection_functions[1].functions.functions = &tables[1];
        raygen::CrossGLRayPipeline pipeline{};
        pipeline.shaders.functions = shaders;
        pipeline.intersection_functions = intersection_functions;
        pipeline.instance_record_offsets = record_offsets.data();
        pipeline.hit_records = hit_records.data();
        pipeline.miss_records = miss_records;
        pipeline.callable_records = callable_records;

        for (uint y = 0; y < 8; ++y) {
            for (uint x = 0; x < 8; ++x) {
                DISPATCH
                float2 uv = (float2{float(x), float(y)} + 0.5f) / float2{8, 8} * 2 - 1;
                ReferencePayload p{{0, 0, 0}, 0, 0, 0};
                trace(camera.flags, camera.mask, camera.record_offset, camera.miss_index, camera.origin.xyz,
                      normalize(camera.forward.xyz + float3{uv.x, uv.y, 0}), 0.001f, 1000, p);
                float4 expected = vector_of<float4>(p.color / 2, p.distance + 1000.0f * p.any_hits);
                float4 pixel = result[y * 8 + x];
                bool same = true;
                for (int i = 0; i < 4; ++i)
                    same = same && std::fabs(pixel[i] - expected[i]) <= 1e-4f * (1 + std::fabs(expected[i]));
                ++pixels, hits += p.distance > 0, any_hits += p.any_hits;
                if (!same && wrong++ < 5)
                    printf("round %d pixel %u %u flags %u: %g %g %g %g, expected %g %g %g %g\n", round, x, y,
                           camera.flags, pixel.x, pixel.y, pixel.z, pixel.w, expected.x, expected.y, expected.z,
                           expected.w);
            }
        }
    }
    printf("%d of %d pixels differ, %d hits, %d any-hit calls\n", wrong, pixels, hits, any_hits);
    return wrong != 0;
}
