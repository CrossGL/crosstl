"""Metal mesh functions that set their primitive count anywhere, in the order that the other targets want.

``set_primitive_count`` may stand behind the outputs, in the branch of one thread or in a function that takes the mesh.
The values are checked by running the GLSL output as a compute shader, whose mesh outputs are shared arrays.
"""

import re
import shutil

import pytest

import crosstl
from tests.kernel_value_helpers import run_code
from tools.coverage import validators

HEADER = """#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float3 c; };
struct P { float3 normal; };
using M = mesh<V, P, 8, 12, topology::triangle>;
constant uchar ind[36] = { 0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 0, 1, 4, 4, 1, 5,
                           2, 3, 6, 6, 3, 7, 0, 2, 4, 4, 2, 6, 1, 3, 5, 5, 3, 7 };
V vertex_of(uint i) { V v; v.p = float4(i + 1); v.c = float3(i); return v; }
P primitive_of(uint i) { P p; p.normal = float3(i + 1); return p; }
"""

TARGETS = [
    ("directx", "hlsl"),
    ("vulkan", "spirv"),
    ("opengl", "glsl"),
    ("slang", "slang"),
    ("wgsl", "wgsl"),
]
CUBE = [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 0, 1, 4, 4, 1, 5]
CUBE += [2, 3, 6, 6, 3, 7, 0, 2, 4, 4, 2, 6, 1, 3, 5, 5, 3, 7]
EACH_THREAD = (
    "constant uint* host [[buffer(0)]], uint lid [[thread_index_in_threadgroup]]"
)

# name: (threads, parameters behind the mesh, other functions, body, primitive count, vertices, primitives, indices)
CASES = {
    # The form of Apple's introduction to mesh shaders.
    "count_last_in_first_thread": (
        36,
        EACH_THREAD,
        "",
        """if (lid < 8) m.set_vertex(lid, vertex_of(lid));
        if (lid < 36) m.set_index(lid, ind[lid]);
        if (lid < 12) m.set_primitive(lid, primitive_of(lid));
        if (lid == 0) m.set_primitive_count(12);""",
        12,
        range(1, 9),
        range(1, 13),
        CUBE,
    ),
    "count_first_in_first_thread": (
        12,
        EACH_THREAD,
        "",
        """uint n = host[0] * 2;
        if (lid == 0) { m.set_primitive_count(n); }
        if (lid < 8) m.set_vertex(lid, vertex_of(lid));
        if (lid < n) {
            m.set_primitive(lid, primitive_of(lid));
            for (uint i = 0; i < 3; ++i) m.set_index(lid * 3 + i, ind[lid * 3 + i]);
        }""",
        8,
        range(1, 9),
        range(1, 9),
        CUBE[:24],
    ),
    "culled": (
        12,
        EACH_THREAD,
        "",
        """if (host[0] == 4) { m.set_primitive_count(0); return; }
        m.set_primitive_count(host[0]);
        m.set_vertex(lid % 8, vertex_of(lid % 8));
        if (lid >= host[0]) return;
        m.set_primitive(lid, primitive_of(lid));""",
        0,
        [],
        [],
        [],
    ),
    "returns_before_the_count": (
        12,
        EACH_THREAD,
        "",
        """if (lid < 8) m.set_vertex(lid, vertex_of(lid));
        if (lid >= host[0]) return;
        uint at = 3 * lid;
        m.set_primitive(lid, primitive_of(lid));
        m.set_index(at + 0, ind[at]); m.set_index(at + 1, ind[at + 1]); m.set_index(at + 2, ind[at + 2]);
        if (lid == 0) m.set_primitive_count(host[0]);""",
        4,
        range(1, 9),
        range(1, 5),
        CUBE[:12],
    ),
    "count_in_the_last_thread": (
        12,
        EACH_THREAD,
        "",
        """if (lid < 8) m.set_vertex(lid, vertex_of(lid));
        if (lid < 5) { m.set_primitive(lid, primitive_of(lid)); m.set_indices(3 * lid, uchar2(1, 2)); m.set_index(3 * lid + 2, lid); }
        if (lid == 11) m.set_primitive_count(lid - 6);""",
        5,
        range(1, 9),
        range(1, 6),
        [corner for lid in range(5) for corner in (1, 2, lid)],
    ),
    "counted_by_a_loop": (
        1,
        "constant uint* host [[buffer(0)]]",
        "",
        """uint n = 0;
        for (uint i = 0; i < 8; ++i) m.set_vertex(i, vertex_of(i));
        for (uint t = 0; t < 12; ++t) {
            if (t % host[0] == 1) continue;
            m.set_primitive(n, primitive_of(t));
            m.set_index(n * 3, ind[t * 3]); m.set_index(n * 3 + 1, ind[t * 3 + 1]); m.set_index(n * 3 + 2, ind[t * 3 + 2]);
            ++n;
        }
        m.set_primitive_count(n);""",
        9,
        range(1, 9),
        [t + 1 for t in range(12) if t % 4 != 1],
        [corner for t in range(12) if t % 4 != 1 for corner in CUBE[3 * t : 3 * t + 3]],
    ),
    "counted_by_a_loop_and_an_index_counter": (
        1,
        "constant uint* host [[buffer(0)]]",
        "",
        """uint n = 0, k = 0;
        for (uint i = 0; i < 8; ++i) m.set_vertex(i, vertex_of(i));
        for (uint t = 0; t < host[0]; ++t) {
            for (uint c = 0; c < 3; ++c) m.set_index(k++, ind[t * 3 + c]);
            m.set_primitive(n++, primitive_of(t));
        }
        m.set_primitive_count(n);""",
        4,
        range(1, 9),
        range(1, 5),
        CUBE[:12],
    ),
    "functions_that_take_the_mesh": (
        12,
        EACH_THREAD,
        """void corner(thread M& mesh, uint i) { mesh.set_vertex(i, vertex_of(i)); }
        static void face(M out, uint t) {
            out.set_primitive(t, primitive_of(t));
            for (uint i = 0; i < 3; ++i) out.set_index(3 * t + i, ind[3 * t + i]);
        }
        void count(M mesh, uint n) { mesh.set_primitive_count(n); }""",
        "if (lid < 8) corner(m, lid); if (lid < 7) face(m, lid); if (lid == 0) count(m, 7);",
        7,
        range(1, 9),
        range(1, 8),
        CUBE[:21],
    ),
    "copies_of_the_mesh_and_templates": (
        12,
        EACH_THREAD,
        """template <typename Mesh> void corner(thread Mesh& mesh, uint i) { mesh.set_vertex(i, vertex_of(i)); }
        template <typename A, typename B, uint NV, uint NP, topology T>
        void face(mesh<A, B, NV, NP, T> out, uint t) {
            if (t >= NP) return;
            out.set_primitive(t, primitive_of(t));
            for (uint i = 0; i < 3; ++i) out.set_index(3 * t + i, ind[3 * t + i]);
        }""",
        """M copy = m;
        thread M& same = m;
        auto other{copy};
        const M last = M(other);
        if (lid < 8) corner(same, lid);
        face(other, lid);
        if (lid == 0) last.set_primitive_count(12);""",
        12,
        range(1, 9),
        range(1, 13),
        CUBE,
    ),
    "returns_before_and_behind_the_count": (
        12,
        EACH_THREAD,
        "",
        """if (lid > 10) { return; }
        m.set_primitive_count(host[0] + 1);
        if (lid < 8) m.set_vertex(lid, vertex_of(lid));
        if (lid > host[0]) return;
        m.set_primitive(lid, primitive_of(lid));
        m.set_indices(lid * 3, uchar2(ind[lid * 3], ind[lid * 3 + 1]));
        m.set_index(lid * 3 + 2, ind[lid * 3 + 2]);
        return;""",
        5,
        range(1, 9),
        range(1, 6),
        CUBE[:15],
    ),
    "count_set_by_several_threads": (
        12,
        EACH_THREAD,
        "",
        """if (lid < 8) { m.set_vertex(lid, vertex_of(lid)); m.set_primitive_count(6); }
        if (lid >= 6) return;
        m.set_primitive(lid, primitive_of(lid));
        for (uint i = 0; i < 3; ++i) m.set_index(lid * 3 + i, ind[lid * 3 + i]);
        m.set_primitive_count(6);""",
        6,
        range(1, 9),
        range(1, 7),
        CUBE[:18],
    ),
    "constant_indices": (
        1,
        "constant uint* host [[buffer(0)]]",
        "",
        """for (int i = 0; i < 4; ++i) m.set_vertex(i, {float4(i + 1), float3(i)});
        m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar2(1, 3));
        m.set_primitive(0, P{float3(1)}); m.set_primitive(1, P{float3(2)});
        m.set_primitive_count(2);""",
        2,
        [1, 2, 3, 4],
        [1, 2],
        [0, 1, 2, 2, 1, 3],
    ),
}


def _source(case):
    threads, parameters, functions, body = CASES[case][:4]
    return (
        f"{HEADER}{functions}\n[[mesh, max_total_threads_per_threadgroup({threads})]]\n"
        f"void main_mesh(M m, {parameters}) {{\n{body}\n}}\n"
    )


def _translate(tmp_path, case, target, **options):
    path = tmp_path / "mesh.metal"
    path.write_text(_source(case) if case in CASES else case)
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=options
    )


def _as_compute(code, threads):
    """The GLSL mesh shader ``code`` as a compute shader that stores what the mesh has in buffer 1."""
    code = re.sub(r"#extension GL_EXT_mesh_shader.*\n|layout\(triangles.*\n", "", code)
    code, varyings = re.subn(
        r"layout\(location = \d+\) (?:perprimitiveEXT )?out", "shared", code
    )
    assert varyings == 2
    code = re.sub(r"gl_MeshVerticesEXT\[(.*?)\]\.gl_Position", r"r_vertices[\1]", code)
    code = code.replace("gl_PrimitiveTriangleIndicesEXT[", "r_indices[")
    code = re.sub(
        r"SetMeshOutputsEXT\((\w+), (.*)\);", r"r_counts = uvec2(\1, \2);", code
    )
    version, rest = code.replace("void main()", "void mesh_main()").split("\n", 1)
    return f"""{version}
#define CROSSGL_WORKGROUP_SIZE_X {threads}
#define CROSSGL_WORKGROUP_SIZE_Y 1
#define CROSSGL_WORKGROUP_SIZE_Z 1
shared vec4 r_vertices[8];
shared uvec3 r_indices[12];
shared uvec2 r_counts;
{re.sub(r"#if defined.GL_SPIRV.*?#elif", "#if", rest, flags=re.S)}
layout(std430, binding = 1) buffer Result {{ int r_result[]; }};
void main() {{
    if (gl_LocalInvocationIndex == 0u) {{
        for (int i = 0; i < 8; ++i) r_vertices[i] = vec4(-1);
        for (int i = 0; i < 12; ++i) {{ normal[i] = vec3(-1); r_indices[i] = uvec3(99); }}
        r_counts = uvec2(99);
    }}
    barrier();
    mesh_main();
    barrier();
    if (gl_LocalInvocationIndex != 0u) return;
    r_result[0] = int(r_counts.y);
    for (int i = 0; i < 8; ++i) r_result[1 + i] = int(r_vertices[i].w);
    for (int i = 0; i < 12; ++i) {{
        r_result[9 + i] = int(normal[i].z);
        for (int c = 0; c < 3; ++c) r_result[21 + 3 * i + c] = int(r_indices[i][c]);
    }}
}}
"""


@pytest.mark.parametrize("chosen_by_the_host", [True, False])
@pytest.mark.parametrize("case", CASES)
def test_the_mesh_has_what_the_function_stored(tmp_path, case, chosen_by_the_host):
    threads = CASES[case][0]
    count, vertices, primitives, indices = CASES[case][4:]
    options = {} if chosen_by_the_host else {"threadgroup_size": (threads, 1, 1)}
    code = _as_compute(_translate(tmp_path, case, "opengl", **options), threads)
    buffers = [("I", [4, 0, 0, 0]), ("i", [0] * 57)]
    result = run_code(tmp_path, "glsl", code, buffers, 1)[1]
    assert result[0] == count
    vertices = list(vertices)
    assert result[1 : 1 + len(vertices)] == vertices
    assert result[9 : 9 + count] == list(primitives)
    assert result[21 : 21 + 3 * count] == list(indices)


@pytest.mark.parametrize(("target", "language"), TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_every_target_accepts_the_mesh(tmp_path, case, target, language):
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    code = _translate(tmp_path, case, target)
    verdict = validators.validate(language, code, "mesh")
    assert verdict.accepted, verdict.log


def test_whole_index_vectors_need_no_shared_memory(tmp_path):
    code = _translate(tmp_path, "count_first_in_first_thread", "directx")
    assert "groupshared" not in code
    assert code.count("SetMeshOutputCounts(") == 1
    assert "Barrier" not in code


@pytest.mark.parametrize("case", CASES)
def test_metal_output_keeps_the_order(tmp_path, case):
    code = _translate(tmp_path, case, "metal")
    assert "threadgroup" not in code.partition("[[mesh")[2].partition(")]] void")[
        2
    ].replace("thread_index_in_threadgroup", "")
    assert ".set_primitive_count(" in code


SIZES = """#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; };
struct Payload { uint3 sizes; };
[[mesh]] void f(mesh<V, void, 3, 1, topology::triangle> m, uint lid [[thread_index_in_threadgroup]],
                uint3 size [[threads_per_threadgroup]], uint3 id [[thread_position_in_threadgroup]]) {
    m.set_primitive_count(1);
    if (lid < 3) { m.set_vertex(lid, V{float4(float3(size), id.x)}); m.set_index(lid, lid); }
}
"""
OBJECT_SIZES = """#include <metal_stdlib>
using namespace metal;
struct Payload { uint3 sizes; };
[[object]] void f(object_data Payload& payload [[payload]], mesh_grid_properties grid,
                  uint lid [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]],
                  uint3 groups [[threadgroups_per_grid]], uint3 all [[threads_per_grid]]) {
    if (lid == 0) payload.sizes = all + groups * size.x;
    grid.set_threadgroups_per_grid(uint3(1, 1, 1));
}
"""


@pytest.mark.parametrize("options", [{}, {"threadgroup_size": (8, 2, 1)}])
@pytest.mark.parametrize("stage", ["mesh", "task"])
@pytest.mark.parametrize(("target", "language"), TARGETS)
def test_the_sizes_of_the_dispatch_are_read(tmp_path, target, language, stage, options):
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    code = _translate(
        tmp_path, SIZES if stage == "mesh" else OBJECT_SIZES, target, **options
    )
    verdict = validators.validate(language, code, stage)
    assert verdict.accepted, verdict.log


def test_hlsl_reads_the_size_from_the_macros_of_the_host(tmp_path):
    code = _translate(tmp_path, SIZES, "directx")
    axes = ", ".join(f"CROSSGL_WORKGROUP_SIZE_{axis}" for axis in "XYZ")
    assert f"uint3 size = uint3({axes});" in code
    code = _translate(tmp_path, SIZES, "directx", threadgroup_size=(8, 2, 1))
    assert "uint3 size = uint3(8, 2, 1);" in code


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's compiler")
@pytest.mark.parametrize("case", CASES)
def test_metal_output_compiles(tmp_path, case):
    verdict = validators.validate("metal", _translate(tmp_path, case, "metal"), "mesh")
    assert verdict.accepted, verdict.log
