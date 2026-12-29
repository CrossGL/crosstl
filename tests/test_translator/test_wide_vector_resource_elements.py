"""64-bit vector element types of HLSL resources keep their type and binding in GLSL and HLSL output."""

import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

MAIN = "[numthreads(1, 1, 1)]\nvoid CSMain(uint3 tid : SV_DispatchThreadID) {{ {} }}\n"

CASES = {
    "unsigned": (
        "RWStructuredBuffer<uint64_t2> data : register(u3);",
        "data[tid.x] = data[tid.x] / uint64_t2(3, 7);",
        "u64vec2 data[]",
    ),
    "signed": (
        "RWStructuredBuffer<int64_t4> data : register(u3);",
        "data[tid.x] = data[tid.x] / int64_t4(3, -7, 9, 1);",
        "i64vec4 data[]",
    ),
    "template": (
        "RWStructuredBuffer<vector<uint64_t, 4> > data : register(u3);",
        "data[tid.x] = data[tid.x] + 1;",
        "u64vec4 data[]",
    ),
    "template-constant": (
        "static const int COUNT = 1;\ntypedef uint64_t Word;\n"
        "RWStructuredBuffer<vector<Word, COUNT * 2> > data : register(u3);",
        "data[tid.x] = data[tid.x] + 1;",
        "u64vec2 data[]",
    ),
    "alias": (
        "typedef uint64_t2 Pair;\nRWStructuredBuffer<Pair> data : register(u3);",
        "data[tid.x] = data[tid.x] * 5;",
        "u64vec2 data[]",
    ),
    "readonly": (
        "StructuredBuffer<int64_t2> source : register(t1);\n"
        "RWStructuredBuffer<int64_t2> data : register(u3);",
        "data[tid.x] = source[tid.x];",
        "i64vec2 data[]",
    ),
}


def translate(tmp_path, name, backend):
    declarations, body, _ = CASES[name]
    path = tmp_path / "in.hlsl"
    path.write_text(f"{declarations}\n{MAIN.format(body)}")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def check(command):
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", CASES)
def test_glsl_buffer_names_the_wide_vector(name, tmp_path):
    code = translate(tmp_path, name, "opengl")
    assert "int64_t2" not in code
    assert "binding = 3" in code
    assert CASES[name][2] in code
    path = tmp_path / "out.comp"
    path.write_text(code)
    check(["glslangValidator", "-G", "-S", "comp", str(path), "-o", str(path) + ".spv"])


@pytest.mark.parametrize("name", CASES)
def test_hlsl_round_trip_compiles(name, tmp_path):
    code = translate(tmp_path, name, "directx")
    assert "register(u3)" in code
    path = tmp_path / "out.hlsl"
    path.write_text(code)
    check(["dxc", "-T", "cs_6_6", "-E", "CSMain", str(path)])


def test_glsl_stores_a_three_component_64_bit_element_in_words(tmp_path):
    source = "RWStructuredBuffer<int64_t3> data : register(u0);\n" + MAIN.format(
        "data[tid.x + 1] = data[tid.x] - int64_t3(3, 8589934592ll, 1);"
    )
    (written,) = kernel_values(
        tmp_path,
        source,
        "opengl",
        [("q", [1, 2, 3, 4, 5, 6, 7])],
        1,
        suffix=".hlsl",
    )
    # HLSL's elements are 24 bytes apart, where std430 gives a three-component vector 32.
    assert written == [1, 2, 3, -2, 2 - 2**33, 2, 7]


def test_template_spelled_elements_translate_like_plain_names(tmp_path):
    template = """
        RWStructuredBuffer<vector<float, 3> > floats : register(u0);
        RWBuffer<vector<uint, 4> > texels : register(u1);
        RWTexture2D<vector<int, 2> > image : register(u2);
        Texture2D<vector<float, 4> > colors : register(t0);
        StructuredBuffer<matrix<float, 2, 3> > matrices : register(t1);
        ConstantBuffer<Block> block : register(b0);
    """
    plain = (
        template.replace("vector<float, 3> ", "float3")
        .replace("vector<uint, 4> ", "uint4")
        .replace("vector<int, 2> ", "int2")
        .replace("vector<float, 4> ", "float4")
        .replace("matrix<float, 2, 3> ", "float2x3")
    )
    body = (
        "floats[0] = colors[tid.xy].xyz + mul(matrices[0], block.a.xyz).xyx; "
        "texels[0] = texels[1]; image[tid.xy] = image[tid.yx] + 1;"
    )
    outputs = []
    for declarations in (template, plain):
        assert ("vector<" in declarations) == (declarations is template)
        path = tmp_path / "in.hlsl"
        path.write_text(
            "struct Block { float4 a; };\n" + declarations + MAIN.format(body)
        )
        outputs.append(
            [
                crosstl.translate(str(path), backend=target, format_output=False)
                for target in ("cgl", "directx", "opengl", "metal")
            ]
        )
    assert outputs[0] == outputs[1]
