// The part of the Metal Shading Language that a translated ray tracing pipeline uses, for a C++ compiler.
//
// The acceleration structure is a list of instances. intersector::intersect visits every candidate in the order of the
// list and calls the intersection function that Metal would call: the one at the sum of the instance's and the
// geometry's intersectionFunctionTableOffset (Metal Shading Language Specification, section 6.18).
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

typedef unsigned int uint;
typedef unsigned char uchar;
#define VECTORS(T)                                                                                                     \
    typedef T T##2 __attribute__((ext_vector_type(2)));                                                                \
    typedef T T##3 __attribute__((ext_vector_type(3)));                                                                \
    typedef T T##4 __attribute__((ext_vector_type(4)));
VECTORS(float)
VECTORS(uint)
VECTORS(int)

template <class T> struct width_of {
    static constexpr int value = 1;
};
template <class T, int N> struct width_of<T __attribute__((ext_vector_type(N)))> {
    static constexpr int value = N;
};

template <class R, class Part> void append(R& result, int& at, Part part) {
    if constexpr (width_of<Part>::value == 1) {
        result[at++] = part;
    } else {
        for (int i = 0; i < width_of<Part>::value; ++i)
            result[at++] = part[i];
    }
}

// Metal's vector constructor: float3(x), float4(xyz, w), float2(uint2).
template <class R, class... Parts> R vector_of(Parts... parts) {
    constexpr int count = (width_of<Parts>::value + ...);
    R result{};
    if constexpr (count == 1) {
        for (int i = 0; i < width_of<R>::value; ++i)
            result[i] = (parts, ...);
    } else {
        static_assert(count == width_of<R>::value, "a vector constructor needs one value for each component");
        int at = 0;
        (append(result, at, parts), ...);
    }
    return result;
}

template <class To, class From> To as_type(From value) {
    static_assert(sizeof(To) == sizeof(From), "as_type keeps the size");
    To result;
    std::memcpy(&result, &value, sizeof(To));
    return result;
}

struct packed_float3 {
    float x, y, z;
};
template <class R> R vector_of(packed_float3 packed) { return R{packed.x, packed.y, packed.z}; }

struct float4x3 {
    float3 columns[4];
    float4x3() = default;
    float4x3(float3 a, float3 b, float3 c, float3 d) : columns{a, b, c, d} {}
};
struct float3x4 {
    float4 columns[3];
};

inline bool all(int3 v) { return v.x && v.y && v.z; }
inline float abs(float a) { return std::fabs(a); }
inline float3 abs(float3 a) { return float3{std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float3 cross(float3 a, float3 b) { return a.yzx * b.zxy - a.zxy * b.yzx; }
inline float3 normalize(float3 a) { return a / std::sqrt(dot(a, a)); }
inline float3 reflect(float3 i, float3 n) { return i - 2 * dot(n, i) * n; }
inline float3 operator*(const float4x3& m, float4 v) {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z + m.columns[3] * v.w;
}
inline float3 operator*(float4 v, const float3x4& m) {
    return float3{dot(v, m.columns[0]), dot(v, m.columns[1]), dot(v, m.columns[2])};
}
inline float3x4 transpose(const float4x3& m) {
    float3x4 result;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            result.columns[i][j] = m.columns[j][i];
    return result;
}

namespace metal {
using std::sqrt;
template <class Signature> struct visible_function_table {
    Signature** functions = nullptr;
    Signature* operator[](uint index) const { return functions[index]; }
};

namespace raytracing {
struct triangle_data {};
struct instancing {};
struct world_space_data {};
enum class intersection_type { none, triangle, bounding_box };
enum class triangle_cull_mode { none, front, back };
enum class geometry_cull_mode { none, triangle, bounding_box };
enum class opacity_cull_mode { none, opaque, non_opaque };
enum class forced_opacity { none, opaque, non_opaque };

struct ray {
    float3 origin, direction;
    float min_distance, max_distance;
    ray(float3 o, float3 d, float low, float high) : origin(o), direction(d), min_distance(low), max_distance(high) {}
};

// A triangle a b c, or a box with the corners a and b. The primitive data of a triangle are its corners.
struct Primitive {
    float3 a, b, c;
    packed_float3 data[3] = {{a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}};
};
struct Geometry {
    bool boxes, opaque;
    uint function_offset;
    std::vector<Primitive> primitives;
};
struct Instance {
    float4x3 object_to_world, world_to_object;
    uint user_id, mask, function_offset;
    std::vector<Geometry> geometries;
};
typedef const std::vector<Instance>* instance_acceleration_structure;

struct Candidate {
    float distance, max_distance;
    float2 barycentrics;
    bool front_facing;
    uint instance, user_id, primitive, geometry;
    float4x3 object_to_world, world_to_object;
    void* payload;
};
struct Decision {
    bool accept = true, continue_search = true;
    float distance = 0;
};
typedef std::vector<std::function<Decision(const Candidate&)>> IntersectionFunctions;
template <class... Tags> struct intersection_function_table {
    const IntersectionFunctions* functions = nullptr;
};

inline bool hits_triangle(const Primitive& p, float3 o, float3 d, Candidate& candidate) {
    float3 e1 = p.b - p.a, e2 = p.c - p.a, q = cross(d, e2), s = o - p.a, r = cross(s, e1);
    float determinant = dot(e1, q);
    if (std::fabs(determinant) < 1e-12f)
        return false;
    float u = dot(s, q) / determinant, v = dot(d, r) / determinant;
    if (u < 0 || v < 0 || u + v > 1)
        return false;
    candidate.distance = dot(e2, r) / determinant;
    candidate.barycentrics = float2{u, v};
    candidate.front_facing = determinant < 0;
    return true;
}

inline bool hits_box(const Primitive& p, float3 o, float3 d, float low, float high) {
    for (int i = 0; i < 3; ++i) {
        float near = (p.a[i] - o[i]) / d[i], far = (p.b[i] - o[i]) / d[i];
        if (near > far)
            std::swap(near, far);
        low = std::fmax(low, near);
        high = std::fmin(high, far);
    }
    return low <= high;
}

template <class... Tags> struct intersector {
    struct result_type {
        intersection_type type = intersection_type::none;
        float distance;
        uint primitive_id, geometry_id, instance_id, user_instance_id;
        float2 triangle_barycentric_coord;
        bool triangle_front_facing;
        float4x3 world_to_object_transform, object_to_world_transform;
        const void* primitive_data;
    };
    triangle_cull_mode triangles = triangle_cull_mode::none;
    geometry_cull_mode geometries = geometry_cull_mode::none;
    opacity_cull_mode opacities = opacity_cull_mode::none;
    forced_opacity forced = forced_opacity::none;
    bool any = false;
    void set_triangle_cull_mode(triangle_cull_mode mode) { triangles = mode; }
    void set_geometry_cull_mode(geometry_cull_mode mode) { geometries = mode; }
    void set_opacity_cull_mode(opacity_cull_mode mode) { opacities = mode; }
    void force_opacity(forced_opacity opacity) { forced = opacity; }
    void accept_any_intersection(bool accept) { any = accept; }

    bool culls(const Geometry& geometry, bool opaque) const {
        return opacities == (opaque ? opacity_cull_mode::opaque : opacity_cull_mode::non_opaque) ||
               geometries == (geometry.boxes ? geometry_cull_mode::bounding_box : geometry_cull_mode::triangle);
    }

    result_type search(ray r, instance_acceleration_structure scene, uint mask, const IntersectionFunctions* functions,
                       void* payload) const {
        result_type result;
        float closest = r.max_distance;
        for (uint i = 0; i < scene->size(); ++i) {
            const Instance& instance = (*scene)[i];
            if (!(instance.mask & mask))
                continue;
            float3 o = instance.world_to_object * vector_of<float4>(r.origin, 1.0f);
            float3 d = instance.world_to_object * vector_of<float4>(r.direction, 0.0f);
            for (uint g = 0; g < instance.geometries.size(); ++g) {
                const Geometry& geometry = instance.geometries[g];
                bool opaque = forced == forced_opacity::none ? geometry.opaque : forced == forced_opacity::opaque;
                if (culls(geometry, opaque))
                    continue;
                uint index = instance.function_offset + geometry.function_offset;
                bool decided = functions && (*functions)[index];
                for (uint p = 0; p < geometry.primitives.size(); ++p) {
                    Candidate candidate{0, closest, {}, false, i, instance.user_id, p, g, instance.object_to_world,
                                        instance.world_to_object, payload};
                    Decision decision;
                    if (geometry.boxes) {
                        if (!decided || !hits_box(geometry.primitives[p], o, d, r.min_distance, closest))
                            continue;
                        decision = (*functions)[index](candidate);
                        candidate.distance = decision.distance;
                        if (!decision.accept || candidate.distance < r.min_distance || candidate.distance > closest)
                            continue;
                    } else {
                        if (!hits_triangle(geometry.primitives[p], o, d, candidate) ||
                            candidate.distance <= r.min_distance || candidate.distance >= closest ||
                            triangles == (candidate.front_facing ? triangle_cull_mode::front : triangle_cull_mode::back))
                            continue;
                        if (!opaque && decided)
                            decision = (*functions)[index](candidate);
                        if (!decision.accept) {
                            if (!decision.continue_search)
                                return result;
                            continue;
                        }
                    }
                    closest = candidate.distance;
                    result = {geometry.boxes ? intersection_type::bounding_box : intersection_type::triangle,
                              closest, p, g, i, instance.user_id, candidate.barycentrics, candidate.front_facing,
                              instance.world_to_object, instance.object_to_world, geometry.primitives[p].data};
                    if (any || !decision.continue_search)
                        return result;
                }
            }
        }
        return result;
    }

    result_type intersect(ray r, instance_acceleration_structure scene, uint mask) const {
        return search(r, scene, mask, nullptr, nullptr);
    }
    template <class Payload>
    result_type intersect(ray r, instance_acceleration_structure scene, uint mask,
                          intersection_function_table<Tags...> table, Payload& payload) const {
        return search(r, scene, mask, table.functions, &payload);
    }
};
} // namespace raytracing
} // namespace metal

#define constant const
#define device
#define thread
#define ray_data
#define kernel
