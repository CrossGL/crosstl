"""The primitives of geometry shaders in Metal output, computed on the CPU.

The mesh function that Metal output writes for a geometry shader is compiled as C++, with a stand-in for the part of Metal
that it uses, and runs for each input primitive, instance of the shader and drawn instance. The primitives are compared
with those of the strips that Direct3D, Vulkan and OpenGL define: the triangle at place ``p`` of a strip has the
vertices ``p``, ``p + 1`` and ``p + 2`` with the last two swapped if ``p`` is odd, and takes its layer, viewport and
number from vertex ``p``.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

STAND_IN = r"""
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>
typedef unsigned int uint;
typedef unsigned char uchar;
#define VECTORS(T)                                      \
    typedef T T##2 __attribute__((ext_vector_type(2))); \
    typedef T T##3 __attribute__((ext_vector_type(3))); \
    typedef T T##4 __attribute__((ext_vector_type(4)));
VECTORS(float)
VECTORS(uint)
VECTORS(uchar)
template <class V> struct element;
template <class T, int N> struct element<T __attribute__((ext_vector_type(N)))> { typedef T type; };
template <class R, class A> R vector_of(A value) {
    if constexpr (std::is_arithmetic<A>::value)
        return R(typename element<R>::type(value));
    else
        return __builtin_convertvector(value, R);
}
template <class R, class A, class B, class... More> R vector_of(A a, B b, More... more) {
    typedef typename element<R>::type T;
    return R{T(a), T(b), T(more)...};
}
template <class To, class From> To as_type(From value) { To result; __builtin_memcpy(&result, &value, 4); return result; }
#define device
#define constant const
#define thread
enum class topology { point = 1, line = 2, triangle = 3 };
template <class T> struct store { typedef std::vector<T> type; };
template <> struct store<void> { typedef std::vector<int> type; };
template <class V, class P, int NV, int NP, topology T> struct made {
    std::vector<V> vertices = std::vector<V>(NV);
    typename store<P>::type primitives = typename store<P>::type(NP);
    std::vector<uint> indices = std::vector<uint>(NP * int(T), 9999u);
    uint count = 0;
};
template <class V, class P, int NV, int NP, topology T> struct mesh {
    static constexpr int corners = int(T);
    made<V, P, NV, NP, T>* to;
    void set_primitive_count(uint n) { assert(n <= NP); to->count = n; }
    void set_vertex(uint i, V v) { assert(i < NV); to->vertices[i] = v; }
    void set_index(uint i, uint v) { assert(i < NP * corners && v < NV); to->indices[i] = v; }
    void set_indices(uint i, uchar2 v) { set_index(i, v.x); set_index(i + 1, v.y); }
    template <class Q> void set_primitive(uint i, Q p) { assert(i < NP); to->primitives[i] = p; }
};
"""

HOST = r"""
template <class V, class P, int NV, int NP, topology T>
void draw(void (*)(mesh<V, P, NV, NP, T>)) {
    std::vector<INPUT> points(2 * PRIMITIVES * CORNERS);
    for (uint i = 0; i < points.size(); ++i) {
        INPUT& v = points[i];
        v.POSITION = float4{float(i), 1, 2, 3};
        v.n = float3{float(i) + 0.25f, 4, 5};
    }
    constexpr uint3 grid = {2, PRIMITIVES, 2};
    for (uint z = 0; z < grid.z; ++z)
        for (uint y = 0; y < grid.y; ++y)
            for (uint x = 0; x < grid.x; ++x) {
                made<V, P, NV, NP, T> out;
                mesh<V, P, NV, NP, T> target{&out};
                CALL;
                for (uint p = 0; p < out.count; ++p) {
                    auto& a = out.primitives[p];
                    printf("%u %u %u: %u %u %u", x, y, z, a.LAYER, a.VIEW, a.NUMBER);
                    for (int c = 0; c < int(T); ++c) {
                        const V& v = out.vertices[out.indices[p * int(T) + c]];
                        printf(" (%g %g %g %g %g)", v.POSITION.x, v.uv_0.x, v.uv_1.x, v.uv_1.y, float(v.id));
                    }
                    printf("\n");
                }
            }
}
int main() { draw(SHAPE); }
"""

HLSL = """
struct In { float4 pos : SV_Position; float3 n : NORMAL; };
struct Out {
    float4 pos : SV_Position; float2 uv[2] : TEXCOORD0; nointerpolation uint id : COLOR0;
    uint layer : SV_RenderTargetArrayIndex; uint view : SV_ViewportArrayIndex; uint number : SV_PrimitiveID;
};
cbuffer Settings : register(b0) { float scale; uint skipped; };

void emit(inout STREAM<Out> stream, In v, uint number, uint copy, uint primitive) {
    Out o;
    o.pos = v.pos * scale;
    o.uv[0] = v.n.xy;
    o.uv[1] = float2(v.n.z, number);
    o.id = number + 100 * copy;
    o.layer = copy;
    o.view = number % 3;
    o.number = primitive * 1000 + number;
    stream.Append(o);
}

[instance(2)]
[maxvertexcount(9)]
void main(INPUT In input[CORNERS], uint primitive : SV_PrimitiveID, uint copy : SV_GSInstanceID,
          inout STREAM<Out> stream) {
    if (primitive == skipped)
        return;
    for (uint i = 0; i < 5; ++i)
        emit(stream, input[i % CORNERS], i, copy, primitive);
    stream.RestartStrip();
    for (uint k = 5; k < 8 + 2 * copy; ++k)
        emit(stream, input[k % CORNERS], k, copy, primitive);
}
"""

GLSL = """#version 450
layout(INPUT, invocations = 2) in;
layout(STREAM, max_vertices = 9) out;
layout(location = 2) in vec3 n[];
layout(location = 0) out vec2 uv[2];
layout(location = 2) flat out uint id;
layout(std140, binding = 0) uniform Settings { float scale; uint skipped; };

void emit(int point, uint number) {
    gl_Position = gl_in[point].gl_Position * scale;
    uv[0] = n[point].xy;
    uv[1] = vec2(n[point].z, number);
    id = number + 100u * uint(gl_InvocationID);
    gl_Layer = gl_InvocationID;
    gl_ViewportIndex = int(number) % 3;
    gl_PrimitiveID = gl_PrimitiveIDIn * 1000 + int(number);
    EmitVertex();
}

void main() {
    if (gl_PrimitiveIDIn == int(skipped))
        return;
    for (int i = 0; i < 5; ++i)
        emit(i % gl_in.length(), uint(i));
    EndPrimitive();
    for (int k = 5; k < 8 + 2 * gl_InvocationID; ++k)
        emit(k % gl_in.length(), uint(k));
}
"""
# Input topology in HLSL and GLSL with its vertices, output topology in both with the vertices of a primitive.
SHAPES = {
    "triangles": (
        ("triangle", "triangles", 3),
        ("TriangleStream", "triangle_strip", 3),
    ),
    "lines": (("lineadj", "lines_adjacency", 4), ("LineStream", "line_strip", 2)),
    "points": (("triangleadj", "triangles_adjacency", 6), ("PointStream", "points", 1)),
}
SCALE, SKIPPED, PRIMITIVES = 0.5, 1, 3
_FLOAT = re.compile(r"(?<![\w.])(\d+\.\d*(?:e[+-]?\d+)?)f?(?![\w.])")
_VECTOR = re.compile(r"(?<![\w.])((?:float|uint|uchar)[234])\s*\(")


def expected(corners, width):
    """What the host prints: the primitives of two strips for each instance of the shader and each primitive."""
    lines = []
    for z in range(2):
        for y in range(PRIMITIVES):
            for x in range(2):
                numbers = [list(range(5)), list(range(5, 8 + 2 * x))]
                if y == SKIPPED:
                    continue
                numbers[1] = numbers[1][:4]  # the mesh holds nine vertices
                for strip in numbers:
                    for p in range(len(strip) - width + 1):
                        order = list(range(p, p + width))
                        if width == 3 and p % 2:
                            order[1:] = order[:0:-1]
                        first = strip[p]
                        text = f"{x} {y} {z}: {x} {first % 3} {y * 1000 + first}"
                        for place in order:
                            number = strip[place]
                            point = (z * PRIMITIVES + y) * corners + number % corners
                            text += f" ({point * SCALE:g} {point + 0.25:g} 5 {number} {number + 100 * x})"
                        lines.append(text)
    return lines


def run(tmp_path, metal, corners, names):
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is not installed")
    entry = re.search(r"geometry_main\((.*?)_crossglMeshOut\)\s*\{", metal, re.S)[1]
    shape = re.search(r"mesh<.*>", entry, re.S)[0]
    arguments = []
    for name in re.findall(r"(\w+) \[\[", entry):
        value = {
            "group": "uint3{x, y, z}",
            "groups": "grid",
            "geometry_main_input_points": "points.data()",
        }.get(name, f"{{{SCALE}f, {SKIPPED}u}}")
        arguments.append(value)
    text = re.sub(r"#include <[^>]*>|using namespace metal;", "", metal)
    text = re.sub(r"\[\[[a-z_, ]+(?:\([^()]*\))?\]\]", "", text)
    text = _VECTOR.sub(r"vector_of<\1>(", _FLOAT.sub(r"\1f", text))
    defines = {
        **names,
        "PRIMITIVES": PRIMITIVES,
        "CORNERS": corners,
        "SHAPE": f"(void (*)({shape}))nullptr",
        "CALL": f"geometry_main({', '.join(arguments)}, target)",
    }
    lines = [f"#define {name} {value}" for name, value in defines.items()]
    source = tmp_path / "geometry.cpp"
    source.write_text("\n".join([STAND_IN, text, *lines, HOST]), encoding="utf-8")
    program = tmp_path / "geometry"
    build = subprocess.run(
        [compiler, "-std=c++17", "-w", str(source), "-o", str(program)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr[:4000]
    result = subprocess.run([str(program)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("language", ["hlsl", "glsl"])
def test_the_mesh_holds_the_primitives_of_the_strips(tmp_path, shape, language):
    (hlsl_in, glsl_in, corners), (hlsl_out, glsl_out, width) = SHAPES[shape]
    if language == "hlsl":
        source = HLSL.replace("STREAM", hlsl_out).replace("INPUT", hlsl_in)
        source = source.replace("CORNERS", str(corners))
        path = tmp_path / "strips.hlsl"
        names = {
            "INPUT": "In",
            "POSITION": "pos",
            "LAYER": "layer",
            "VIEW": "view",
            "NUMBER": "number",
        }
    else:
        source = GLSL.replace("STREAM", glsl_out).replace("INPUT", glsl_in)
        path = tmp_path / "strips.geom"
        names = {
            "INPUT": "GeometryInput",
            "POSITION": "position",
            "LAYER": "layer",
            "VIEW": "viewportIndex",
            "NUMBER": "primitiveID",
        }
    path.write_text(source, encoding="utf-8")
    metal = crosstl.translate(str(path), backend="metal", format_output=False)

    assert run(tmp_path, metal, corners, names) == expected(corners, width)
