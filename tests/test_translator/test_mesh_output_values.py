"""The values that mesh shaders in Metal output give their vertices and primitives, computed on the CPU.

An HLSL or GLSL mesh shader writes the members, elements and components of its outputs one by one, in any order and from
any invocation. Metal's ``mesh.set_vertex(i, value)`` stores a whole vertex. The loops and the arithmetic of the programs
below mean the same in C++, so that each program runs twice: as C++ on plain arrays, and as its translation to Metal with
stand-ins for the part of Metal that mesh functions use, one thread for each invocation.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.mesh_output_values import MeshValueError

STAND_INS = r"""
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>
typedef unsigned int uint;
#define VECTORS(T) typedef T T##2 __attribute__((ext_vector_type(2))); typedef T T##3 __attribute__((ext_vector_type(3))); \
    typedef T T##4 __attribute__((ext_vector_type(4)));
VECTORS(float) VECTORS(uint) VECTORS(int)
template <class T> struct width_of { static constexpr int value = 1; };
template <class T, int N> struct width_of<T __attribute__((ext_vector_type(N)))> { static constexpr int value = N; };
template <class R, class Part> void append(R& result, int& at, Part part) {
    if constexpr (width_of<Part>::value == 1) result[at++] = part;
    else for (int i = 0; i < width_of<Part>::value; ++i) result[at++] = part[i];
}
template <class R, class... Parts> R vector_of(Parts... parts) {
    R result{};
    if constexpr ((width_of<Parts>::value + ...) == 1) result = (R)(parts, ...);
    else { int at = 0; (append(result, at, parts), ...); }
    return result;
}
// HLSL's matrix has rows, Metal's has columns.
struct float3x2 {
    float2 rows[3];
    float2& operator[](int i) { return rows[i]; }
    float3 column(int i) const { return float3{rows[0][i], rows[1][i], rows[2][i]}; }
};
struct float2x3 {
    float3 columns[2];
    float3& operator[](int i) { return columns[i]; }
};
struct Barrier {
    std::mutex mutex; std::condition_variable passed; int count = 0, waiting = 0, round = 0;
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        int mine = round;
        if (++waiting == count) { waiting = 0; ++round; passed.notify_all(); }
        else passed.wait(lock, [&] { return round != mine; });
    }
} barrier;
enum class mem_flags { mem_threadgroup };
inline void threadgroup_barrier(mem_flags) { barrier.wait(); }
enum class topology { triangle, line };
template <class V, int N> struct Store {
    static inline V values[N]{};
    void set(uint i, const V& value) { if (i < N) values[i] = value; }
};
template <int N> struct Store<void, N> { template <class Q> void set(uint, const Q&) {} };
template <class V, class P, int NV, int NP, topology T> struct mesh {
    static inline uint indices[NP * 3]{};
    void set_vertex(uint i, const V& value) const { std::lock_guard<std::mutex> l(lock); Store<V, NV>().set(i, value); }
    template <class Q> void set_primitive(uint i, const Q& value) const {
        std::lock_guard<std::mutex> l(lock); Store<P, NP>().set(i, value);
    }
    void set_index(uint i, uint value) const { if (i < NP * 3) indices[i] = value; }
    void set_primitive_count(uint) const {}
    static inline std::mutex lock;
};
template <class T> void show(T x) {
    if constexpr (width_of<T>::value == 1) printf(" %g", (double)x);
    else for (int i = 0; i < width_of<T>::value; ++i) printf(" %g", (double)x[i]);
}
template <class Body> void in_threads(int count, Body body) {
    barrier.count = count;
    std::vector<std::thread> threads;
    for (int i = 0; i < count; ++i) threads.emplace_back([=] { body((uint)i); });
    for (auto& thread : threads) thread.join();
}
"""
SIMPLE = "struct V { float4 p SEMANTIC(SV_Position); float2 uv SEMANTIC(UV); float n SEMANTIC(N); };\n"
PARTS = "struct V { float4 p SEMANTIC(SV_Position); float3x2 m SEMANTIC(M); float2 a[2] SEMANTIC(A); };\n"
PRIMITIVE = "struct P { uint id SEMANTIC(SV_PrimitiveID); float k SEMANTIC(K); float2 q SEMANTIC(Q); };\n"
ENTRY = """[numthreads(THREADS, 1, 1)] [outputtopology("triangle")]
void main(uint t : SV_GroupIndex, uint3 group : SV_GroupID, out vertices V v[6], out indices uint3 tri[2]PRIMITIVES) {
    SetMeshOutputCounts(6, 2);
    BODY
}
"""
PLACES = "for (uint k = 0; k < 6; k++) { v[k].p = float4(k, k * 2, 0, 1); v[k].uv = float2(k, 1); }"
# name -> (structures, threads, body, the parts of a vertex, the parts of a primitive)
PROGRAMS = {
    "two_loops": (
        SIMPLE,
        1,
        "for (uint i = 0; i < 6; i++) { v[i].p = float4(i, 1, 2, 3); }"
        " for (uint j = 0; j < 6; j++) { v[j].uv = float2(j, 7); v[j].n = j * 3; }",
        "p uv n",
        "",
    ),
    "two_loops_in_threads": (
        SIMPLE,
        3,
        "for (uint i = t; i < 6; i += 3) { v[i].p = float4(i, t, 2, 3); }"
        " for (uint j = 0; j < 2; j++) { v[t * 2 + j].uv = float2(j, t); v[t * 2 + j].n = j * 3 + t; }",
        "p uv n",
        "",
    ),
    "components": (
        SIMPLE,
        6,
        "v[t].p.xy = float2(t, 5); v[t].p.w = 1; v[t].p.z = t * 0.5; v[t].uv.y = 2; v[t].uv.x = t + 1; v[t].n = 1;"
        " v[t].n += t;",
        "p uv n",
        "",
    ),
    "branches": (
        SIMPLE,
        1,
        "for (uint i = 0; i < 6; i++) { v[i].p = float4(i, 1, 2, 3); if (i > 2) { v[i].uv = float2(1, i); v[i].n = 4; }"
        " else { v[i].uv = float2(2, 0); v[i].n = i; } if (i == 4) v[i].n = 9; }",
        "p uv n",
        "",
    ),
    "a_branch_after_a_whole_vertex": (
        SIMPLE,
        1,
        "for (uint i = 0; i < 6; i++) { V o; o.p = float4(i, 1, 2, 3); o.uv = float2(i, i); o.n = 2; v[i] = o;"
        " if (i > 2) v[i].uv.y = 8; }",
        "p uv n",
        "",
    ),
    "one_vertex_later": (
        SIMPLE,
        1,
        PLACES + " for (uint i = 0; i < 6; i++) v[i].n = 1; v[4].n = 3; v[4].uv.x = 9;",
        "p uv n",
        "",
    ),
    "an_index_that_comes_twice": (
        SIMPLE,
        1,
        PLACES
        + " for (uint i = 0; i < 12; i++) { uint half_i = i / 2; if (i % 2 == 0) v[half_i].n = i; else v[half_i].uv.y = i; }",
        "p uv n",
        "",
    ),
    "an_index_of_two_loops": (
        SIMPLE,
        1,
        PLACES
        + " for (uint r = 0; r < 2; r++) for (uint c = 0; c < 3; c++) { v[r * 3 + c].n = r + c * 2; }"
        + " for (uint x = 0; x < 2; x++) for (uint y = 0; y < 2; y++) { if (x == 0) v[x + y].uv.x = 40; else v[x + y].uv.y = 50; }",
        "p uv n",
        "",
    ),
    "a_counter": (
        SIMPLE,
        1,
        "uint at = 0; while (at < 6) { v[at].p = float4(at, 0, 0, 1); v[at].uv.x = at; v[at].uv.y = 1; v[at].n = at; at++; }",
        "p uv n",
        "",
    ),
    "a_counter_that_waits": (
        SIMPLE,
        1,
        PLACES
        + " uint at = 0; for (uint i = 0; i < 12; i++) { if (i % 2 == 0) v[at].n = i; else v[at].uv.x = i * 2;"
        " if (i % 2 == 1) at++; }",
        "p uv n",
        "",
    ),
    "other_invocations": (
        SIMPLE,
        6,
        "v[t].p = float4(t, 1, 1, 1); v[(t + 1) % 6].uv = float2(t, 3); v[5 - t].n = t;",
        "p uv n",
        "",
    ),
    "an_early_return": (
        SIMPLE,
        8,
        "if (t >= 6) return; v[t].p = float4(t, 1, 1, 1); if (t == 3) { v[3].uv = float2(0, 1); v[3].n = 5; return; }"
        " v[t].uv = float2(t, 2); v[t].n = t;",
        "p uv n",
        "",
    ),
    "parts_of_a_matrix_and_an_array": (
        PARTS,
        1,
        "for (uint i = 0; i < 6; i++) { v[i].p = float4(i, 1, 2, 3); for (uint r = 0; r < 3; r++) { v[i].m[r][0] = r + i;"
        " v[i].m[r][1] = r * i; } v[i].a[i % 2] = float2(i, 1); v[i].a[(i + 1) % 2].x = 3; v[i].a[(i + 1) % 2].y = i; }",
        "p m.column(0) m.column(1) a[0] a[1]",
        "",
    ),
    "parts_of_a_matrix_in_threads": (
        PARTS,
        6,
        "v[t].p = float4(t, 1, 2, 3); v[t].a[0] = 1; v[t].a[1] = t; v[(t + 2) % 6].m[1] = float2(t, 1);"
        " v[t].m[0] = float2(1, t); v[t].m[2].x = t; v[t].m[2].y = 4;",
        "p m.column(0) m.column(1) a[0] a[1]",
        "",
    ),
    "primitives": (
        SIMPLE + PRIMITIVE,
        2,
        "for (uint i = 0; i < 3; i++) { v[t * 3 + i].p = float4(i, t, 0, 1); v[t * 3 + i].uv = 0; v[t * 3 + i].n = t; }"
        " prim[t].id = t + 4; tri[t] = uint3(t * 3, t * 3 + 1, t * 3 + 2); prim[1 - t].k = t * 2; prim[t].q.x = 1;"
        " prim[t].q.y = t;",
        "p uv n",
        "id k q",
    ),
}
_VECTOR = re.compile(r"\b((?:float|uint|int)[234])\(")
_FLOAT = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")


def _as_cpp(text):
    """``text`` with the spellings that C++ lacks, and with memory of the workgroup that the threads share."""
    text = re.sub(r"#include <[^>]*>|using namespace metal;", "", text)
    text = re.sub(r"\[\[[a-z_]+(?:\([^()]*\))?(?:,[^\]]*)?\]\]", "", text)
    text = re.sub(r"\bthreadgroup (?=\w+ \w+(?:\[|;))", "static ", text)
    return _VECTOR.sub(r"vector_of<\1>(", _FLOAT.sub(r"\1f", text))


def _hlsl(structures, threads, body, primitives):
    return re.sub(r"SEMANTIC\((\w+)\)", r": \1", structures) + ENTRY.replace(
        "THREADS", str(threads)
    ).replace("PRIMITIVES", ", out primitives P prim[2]" if primitives else "").replace(
        "BODY", body
    )


def _reference(name, structures, threads, body, vertex, primitive):
    """A C++ function that runs ``body`` for each invocation, one after the other, and prints the outputs."""
    shows = "".join(f" show(v[i].{part});" for part in vertex.split())
    shown = "".join(f" show(prim[i].{part});" for part in primitive.split())
    declared = re.sub(r"SEMANTIC[(]\w+[)]", "", _as_cpp(structures))
    return f"""namespace source_{name} {{
{declared}
static V v[6]; static uint3 tri[2]; {"static P prim[2];" if primitive else ""}
void invocation(uint t) {{ {_as_cpp(body)} }}
void run() {{
    for (uint t = 0; t < {threads}; t++) invocation(t);
    printf("source {name}:");
    for (int i = 0; i < 6; i++) {{{shows} }}
    for (int i = 0; i < 2; i++) {{{shown} show(tri[i]); }}
    printf("\\n");
}}
}}
"""


def _translation(name, metal, threads):
    """The Metal text ``metal`` in a namespace, with a function that runs its threads and prints the outputs."""
    entry = re.search(r"\[\[mesh.*?\]\]\s*void\s+(\w+)\((.*?)\)\s*\{", metal, re.S)
    mesh = re.search(r"mesh<(\w+), (\w+), 6, 2, topology::triangle>", entry[2])
    arguments = {
        "thread_index_in_threadgroup": "t",
        "threadgroup_position_in_grid": "uint3{0, 0, 0}",
    }
    given = [arguments[each] for each in re.findall(r"\[\[(\w+)\]\]", entry[2])]
    shows = []
    for structure, output in ((mesh[1], "v"), (mesh[2], "p")):
        declared = re.search(rf"struct {structure} \{{(.*?)\}};", metal, re.S)
        members = re.findall(r"(\w+)\s*\[\[", declared[1]) if declared else []
        shows.append("".join(f" show({output}.{member});" for member in members))
    primitive = (
        ""
        if mesh[2] == "void"
        else f"const auto& p = Store<{mesh[2]}, 2>::values[i];{shows[1]}"
    )
    return f"""namespace metal_{name} {{
{_as_cpp(metal)}
void run() {{
    typedef {mesh[0]} Mesh;
    in_threads({threads}, [](uint t) {{ {entry[1]}({", ".join([*given, "Mesh()"])}); }});
    printf("metal {name}:");
    for (int i = 0; i < 6; i++) {{ const auto& v = Store<{mesh[1]}, 6>::values[i];{shows[0]} }}
    for (int i = 0; i < 2; i++) {{ {primitive} for (int k = 0; k < 3; k++) show(Mesh::indices[i * 3 + k]); }}
    printf("\\n");
}}
}}
"""


def _run(tmp_path, parts, names):
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is not installed")
    calls = "".join(f"source_{name}::run(); metal_{name}::run(); " for name in names)
    source = tmp_path / "meshes.cpp"
    source.write_text(
        "\n".join([STAND_INS, *parts, f"int main() {{ {calls} }}"]), encoding="utf-8"
    )
    program = tmp_path / "meshes"
    build = subprocess.run(
        [compiler, "-std=c++17", "-O0", "-w", "-pthread"]
        + [str(source), "-o", str(program)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr[:4000]
    run = subprocess.run([str(program)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return dict(line.split(":", 1) for line in run.stdout.splitlines())


def test_metal_meshes_hold_what_the_source_writes(tmp_path):
    parts = []
    for name, (structures, threads, body, vertex, primitive) in PROGRAMS.items():
        path = tmp_path / f"{name}.hlsl"
        path.write_text(_hlsl(structures, threads, body, primitive), encoding="utf-8")
        metal = crosstl.translate(str(path), "metal", format_output=False)
        parts.append(
            _reference(name, structures, threads, body, vertex, primitive)
            + _translation(name, metal, threads)
        )
    found = _run(tmp_path, parts, PROGRAMS)
    wrong = {
        name: (found[f"source {name}"], found[f"metal {name}"])
        for name in PROGRAMS
        if found[f"source {name}"] != found[f"metal {name}"]
    }
    assert wrong == {}


GLSL = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 3) in;
layout(triangles, max_vertices = 6, max_primitives = 2) out;
layout(location = 0) out vec2 uv[];
layout(location = 1) out Block { float n; mat3x2 m; } b[];
layout(location = 5) perprimitiveEXT out vec2 q[];
void main() {
    uint t = gl_LocalInvocationIndex;
    SetMeshOutputsEXT(6, 2);
    for (uint i = t; i < 6; i += 3) gl_MeshVerticesEXT[i].gl_Position = vec4(i, t, 2, 3);
    for (uint j = 0; j < 2; j++) {
        uint i = t * 2 + j;
        uv[i].x = j; uv[i].y = t; b[i].n = i * 3; b[i].n *= 0.5;
        b[i].m[1] = vec2(i, 1); b[i].m[0] = vec2(1, t); b[i].m[2].x = 4; b[i].m[2].y = i;
    }
    if (t < 2) { q[t].y = t + 1; q[t].x = 7; gl_PrimitiveTriangleIndicesEXT[t] = uvec3(t, t + 1, 5); }
}
"""


def test_glsl_mesh_outputs_are_written_in_parts(tmp_path):
    path = tmp_path / "parts.mesh"
    path.write_text(GLSL, encoding="utf-8")
    metal = crosstl.translate(str(path), "metal", format_output=False)
    source = """namespace source_glsl {
void run() {
    printf("source glsl:");
    for (int i = 0; i < 6; i++)
        printf(" %d %d 2 3 %d %d %g 1 %d %d 1 4 %d", i, i % 3, i % 2, i / 2, i * 1.5, i / 2, i, i);
    for (int t = 0; t < 2; t++) printf(" 7 %d %d %d 5", t + 1, t, t + 1);
    printf("\\n");
}
}
"""
    found = _run(tmp_path, [source, _translation("glsl", metal, 3)], ["glsl"])
    assert found["metal glsl"] == found["source glsl"]


def _translated(tmp_path, *program):
    path = tmp_path / "mesh.hlsl"
    path.write_text(_hlsl(*program), encoding="utf-8")
    return crosstl.translate(str(path), "metal", format_output=False)


def test_a_local_collects_the_parts_of_one_element(tmp_path):
    body = "for (uint i = 0; i < 6; i++) { v[i].p = 1; v[i].uv.x = i; v[i].uv.y = 2; v[i].n = 3; }"
    metal = _translated(tmp_path, SIMPLE, 1, body, "")
    assert "threadgroup V" not in metal
    assert metal.count("set_vertex(") == 1


def test_more_memory_than_a_threadgroup_has_is_refused(tmp_path):
    body = "for (uint i = 0; i < 6; i++) v[i].p = 1; for (uint j = 0; j < 6; j++) v[j].k[t] = 2;"
    large = "struct V { float4 p SEMANTIC(SV_Position); float4 k[400] SEMANTIC(K); };\n"
    with pytest.raises(MeshValueError, match="38496 bytes to collect"):
        _translated(tmp_path, large, 2, body, "")


def test_a_return_inside_a_loop_is_refused(tmp_path):
    body = "v[(t + 1) % 6].uv = 1; for (uint i = 0; i < 6; i++) { if (i == t) return; v[i].p = 1; }"
    with pytest.raises(MeshValueError, match="returns from inside a loop"):
        _translated(tmp_path, SIMPLE, 6, body, "")


def test_an_output_that_is_assigned_as_an_array(tmp_path):
    body = "V copy[6]; for (uint i = 0; i < 6; i++) { copy[i].p = i; copy[i].uv = 1; copy[i].n = 2; } v = copy;"
    metal = _translated(tmp_path, SIMPLE, 1, body, "")
    assert "V mesh_vertices[6];" in metal
    assert "set_vertex(vertex_index, mesh_vertices[vertex_index]);" in metal


def test_shared_matrix_components_are_scalar_stores(tmp_path):
    structures, threads, body, _, primitive = PROGRAMS["parts_of_a_matrix_in_threads"]
    metal = _translated(tmp_path, structures, threads, body, primitive)
    before, after = metal.split("threadgroup_barrier(")
    # Rows 0 and 1 come from different invocations. Updating a component of
    # a float3 can load and replace the entire column, losing another row.
    shared = re.search(r"threadgroup (\w+) mesh_vertices\[6\];", before)
    assert shared
    fields = re.search(rf"struct {shared[1]} \{{(.*?)\}};", before, re.S)
    assert "float m[2][3];" in fields[1]
    assert "mesh_vertices[(t + 2) % 6].m[1][1]" in before
    assert "mesh_vertices[t].m[1][0]" in before
    for col in range(2):
        assert f"m_{col} = float3(" in after
        for row in range(3):
            assert f".m[{col}][{row}]" in after


def test_single_invocation_keeps_ordinary_mesh_matrices(tmp_path):
    structures, threads, body, _, primitive = PROGRAMS["parts_of_a_matrix_and_an_array"]
    metal = _translated(tmp_path, structures, threads, body, primitive)
    assert "float2x3 m;" in metal
    assert "float m[2][3];" not in metal
    assert "threadgroup_barrier" not in metal


def test_shared_scalar_storage_keeps_rectangular_matrix_dimensions(tmp_path):
    body = (
        "v[t].p = float4(t, 1, 2, 3);"
        " v[(t + 2) % 6].m[1] = float3(t, 1, 2);"
        " v[t].m[0] = float3(1, t, 3);"
    )
    structures = "struct VStorage { float k; };\n" + PARTS.replace(
        "float3x2", "float2x3"
    )
    metal = _translated(tmp_path, structures, 6, body, "")
    assert "threadgroup VStorage1 mesh_vertices[6];" in metal
    assert "float m[3][2];" in metal
    assert "m_2 = float2(mesh_value.m[2][0], mesh_value.m[2][1]);" in metal


@pytest.mark.parametrize("read", ["float3x2 matrix = v[t].m;", "V whole = v[t];"])
def test_shared_matrix_or_vertex_read_keeps_the_declared_type(tmp_path, read):
    body = (
        "v[t].p = float4(t, 1, 2, 3);"
        " v[t].m[0] = float2(t, 1); v[t].m[1] = float2(t, 2); v[t].m[2] = float2(t, 3);"
        " v[(t + 2) % 6].a[0] = float2(0, t); " + read
    )
    metal = _translated(tmp_path, PARTS, 6, body, "")
    assert "threadgroup V mesh_vertices[6];" in metal
    assert "float m[2][3];" not in metal
