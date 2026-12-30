"""Mesh shaders that declare their outputs with Slang's ``OutputVertices<V, N>``, and that write outputs in parts.

The GLSL output runs as a compute shader whose shared arrays stand for the mesh. The SPIR-V output is read back as GLSL
for that.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import run_code
from tools.coverage import validators

SOURCE = """
struct V { float4 p : SV_Position; float2 uv : UV; float3 n : N; };
struct M { float4 p : SV_Position; float a[2] : A; };
struct W { float4 p : SV_Position; float3x2 m : M; };
struct P { uint id : SV_PrimitiveID; float4 k : K; };

[outputtopology("triangle")] [numthreads(3, 1, 1)]
[shader("mesh")]
void main(uint t : SV_GroupIndex, OutputVertices<TYPE, 6> v, OutputIndices<uint3, 2> tri PRIMITIVES) {
    SetMeshOutputCounts(6, 2);
    for (uint i = t; i < 6; i += 3) {
        v[i].p = float4(i, t, 2, 3);
        v[i].p[1] = 4;
        tri[i % 2] = uint3(0, 1, i);
    }
    for (uint j = 0; j < 2; j++) {
        uint i = t * 2 + j;
        BODY
    }
    if (t < 2) {
        FACE
    }
}
"""
CASES = {
    "vectors": (
        "V",
        """v[i].uv[j] = i; v[i].uv[1 - j] = 9;
        v[i].n = t; v[i].n[1] = 7; v[i].n.zx = float2(5, i);""",
        "prim[t].id = t; prim[t].k = 1; prim[t].k[t] = 3; prim[t].k.zw = float2(8, t);",
        {
            "uv": [[0, 9], [9, 1], [2, 9], [9, 3], [4, 9], [9, 5]],
            "n": [[i, 7, 5] for i in range(6)],
            "k": [[3, 1, 8, 0], [1, 3, 8, 1]],
        },
    ),
    "arrays": (
        "M",
        "v[i].a[0] = 1; v[i].a[1] = 2; v[i].a[j] = i + 3;",
        "",
        {"a": [[3, 2], [1, 4], [5, 2], [1, 6], [7, 2], [1, 8]]},
    ),
    "matrices": (
        "W",
        """v[i].m[1] = float2(i, 1); v[i].m[0] = float2(6, t); v[i].m[2] = 4;
        v[i].m[2][1] = 5; v[i].m[j].x = 8;""",
        "",
        # The columns of the CrossGL matrix are the columns of the Slang one.
        {
            "m": [
                [6 if i % 2 else 8, 8 if i % 2 else i, 4, i // 2, 1, 5]
                for i in range(6)
            ]
        },
    ),
}
SCALARS = {"uv": 2, "n": 3, "k": 4, "a": 2, "m": 6}


def _translate(tmp_path, case, target):
    kind, body, face, _values = CASES[case]
    source = SOURCE.replace("BODY", body).replace("FACE", face).replace("TYPE", kind)
    primitives = ", OutputPrimitives<P, 2> prim" if face else ""
    path = tmp_path / "mesh.slang"
    path.write_text(source.replace("PRIMITIVES", primitives))
    return crosstl.translate(str(path), backend=target, format_output=False)


def _as_compute(code, names):
    """The GLSL mesh shader ``code`` as a compute shader that stores its outputs, vertex by vertex, in a buffer."""
    code = re.sub(r"#extension GL_EXT_mesh_shader.*\n|layout\(triangles.*\n", "", code)
    code = re.sub(r"layout\(location = \d+\) (?:perprimitiveEXT )?out", "shared", code)
    code = re.sub(r"gl_MeshVerticesEXT\[(.*?)\]\.gl_Position", r"r_position[\1]", code)
    code = re.sub(r"gl_MeshPrimitivesEXT\[(.*?)\]\.gl_PrimitiveID", r"r_id[\1]", code)
    code = code.replace("gl_PrimitiveTriangleIndicesEXT[", "r_indices[")
    code = re.sub(r"SetMeshOutputsEXT\(.*\);", "", code)
    version, rest = code.replace("void main()", "void mesh_main()").split("\n", 1)
    stores, place = [], 20
    for name in names:
        lanes, count = SCALARS[name], 2 if name == "k" else 6
        output = re.search(rf"shared \w+ (\w*?_)?{name}\[{count}\]", code)
        output = output[0].split()[-1]
        part = "[c / 3][c % 3]" if name == "m" else "[c]"
        stores.append(
            f"for (int i = 0; i < {count}; ++i) for (int c = 0; c < {lanes}; ++c) "
            f"r_result[{place} + {lanes} * i + c] = {output.split('[')[0]}[i]{part};"
        )
        place += lanes * count
    return f"""{version}
shared vec4 r_position[6];
shared uvec3 r_indices[2];
shared int r_id[2];
{rest}
layout(std430, binding = 0) buffer Result {{ float r_result[]; }};
void main() {{
    mesh_main();
    barrier();
    if (gl_LocalInvocationIndex != 0u) return;
    for (int i = 0; i < 6; ++i) {{ r_result[i] = r_position[i].x; r_result[6 + i] = r_position[i].y; }}
    for (int i = 0; i < 2; ++i) r_result[12 + i] = float(r_indices[i].z % 2u);
    {' '.join(stores)}
}}
"""


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
@pytest.mark.parametrize("case", CASES)
def test_the_mesh_has_what_the_function_stored(tmp_path, case, target):
    code = _translate(tmp_path, case, target)
    if target == "vulkan":
        path = tmp_path / "mesh.spvasm"
        path.write_text(code)
        code = crosstl.translate(str(path), backend="opengl", format_output=False)
    outputs = CASES[case][3]
    code = _as_compute(code, outputs)
    result = run_code(tmp_path, "glsl", code, [("f", [0.0] * 80)], 1)[0]
    assert result[:14] == [0, 1, 2, 3, 4, 5, *[4] * 6, 0, 1]
    place = 20
    for values in outputs.values():
        expected = [number for row in values for number in row]
        assert result[place : place + len(expected)] == expected
        place += len(expected)


@pytest.mark.parametrize(
    ("target", "language"),
    [
        ("directx", "hlsl"),
        ("opengl", "glsl"),
        ("vulkan", "spirv"),
        ("wgsl", "wgsl"),
        ("slang", "slang"),
    ],
)
@pytest.mark.parametrize("case", CASES)
def test_the_target_accepts_the_mesh(tmp_path, case, target, language):
    if target == "wgsl" and case != "vectors":
        pytest.skip("WGSL has no mesh outputs that are arrays or matrices")
    if target == "directx" and case == "matrices":
        pytest.skip("DXC 1.9 crashes when a mesh output's matrix is written in parts")
    if target == "slang" and case == "matrices":
        pytest.skip("slangc 2026.20 writes invalid SPIR-V for matrix outputs of a mesh")
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    code = _translate(tmp_path, case, target)
    verdict = validators.validate(language, code, "mesh")
    assert verdict.accepted, verdict.log
