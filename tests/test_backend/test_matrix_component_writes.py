"""HLSL and Slang writes to a matrix row, to part of one and to free elements become component writes.

A row (``m[i] = v``) of a matrix used to be written by a helper that takes the whole matrix as ``inout``. In a buffer
or in groupshared memory that loads and stores the other rows too, which other invocations may be writing. A write to
part of a row (``world[3].xyz = p``) and to several elements (``m._m00_m11 = v``) was refused.
"""

import pytest

import crosstl
from crosstl.backend.DirectX.DirectxCrossGLCodeGen import HLSLToCrossGLConverter
from crosstl.backend.DirectX.DirectxLexer import HLSLLexer
from crosstl.backend.DirectX.DirectxParser import HLSLParser
from crosstl.backend.import_refusals import (
    DirectXImportRefused,
    SlangImportRefused,
)
from tests.test_translator.test_slang_value_resizes import compile_slang, run_compute

PROGRAM = """
struct Bone { row_major float3x4 pose; float4x4 world; };
RWStructuredBuffer<float> outp%s;
RWStructuredBuffer<Bone> bones%s;
groupshared float3x3 shared_m;
float3 next(inout uint i) { i += 1; return float3(i, 2, 3); }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float4x4 m = (float4x4)0;
    m[3].xyz = float3(1, 2, 3);
    m[0].wx = float2(4, 5);
    m[1] += float4(1, 1, 1, 1);
    m[1].yz *= 7.0;
    m._m22_m33 = float2(8, 9);
    m._21_12 += 1.5;
    int k = 2;
    m[k] = m[3];
    m[int(m._m10)] = 6.0;
    uint i = 0;
    shared_m[0] = float3(1, 2, 3);
    shared_m[1] = float3(4, 5, 6);
    shared_m[2] = next(i);
    shared_m[i].xz = shared_m[i].zx;
    bones[id.x + 1].pose[1] = float4(1, 2, 3, 4);
    bones[id.x + 1].pose[2].zw = float2(10, 11);
    bones[id.x + 1].world[3].xyz = mul(shared_m, float3(1, 1, 2));
    bones[id.x + 1].world._m00_m11_m22 += 2.0;
    int r, c;
    for (r = 0; r < 4; r++) for (c = 0; c < 4; c++) outp[r * 4 + c] = m[r][c];
    for (r = 0; r < 3; r++) for (c = 0; c < 4; c++) outp[16 + r * 4 + c] = bones[1].pose[r][c];
    for (r = 0; r < 4; r++) for (c = 0; c < 4; c++) outp[28 + r * 4 + c] = bones[1].world[r][c];
    for (r = 0; r < 3; r++) for (c = 0; c < 3; c++) outp[44 + r * 3 + c] = shared_m[r][c];
}
"""
SOURCES = {
    "hlsl": PROGRAM % (" : register(u0)", " : register(u1)"),
    "slang": PROGRAM % ("", ""),
}
# Row by row, as both languages index; DXC's and slangc's own SPIR-V compute these values.
EXPECTED = [
    *(5.0, 1.5, 0.0, 4.0),
    *(2.5, 7.0, 7.0, 1.0),
    *(6.0, 6.0, 6.0, 6.0),
    *(1.0, 2.0, 3.0, 9.0),
    *(0.0, 0.0, 0.0, 0.0),
    *(1.0, 2.0, 3.0, 4.0),
    *(0.0, 0.0, 10.0, 11.0),
    *(2.0, 0.0, 0.0, 0.0),
    *(0.0, 2.0, 0.0, 0.0),
    *(0.0, 0.0, 2.0, 0.0),
    *(9.0, 19.0, 9.0, 0.0),
    *(1.0, 2.0, 3.0),
    *(6.0, 5.0, 4.0),
    *(1.0, 2.0, 3.0),
]
BACKENDS = {"hlsl": "directx", "slang": "slang"}


def translate(tmp_path, source, language, target):
    path = tmp_path / f"probe.{language}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend=target, source_backend=BACKENDS[language]
    )


def kernel(language, body, declarations=""):
    registers = (" : register(u0)",) if language == "hlsl" else ("",)
    return (
        "RWStructuredBuffer<float> outp%s;\n" % registers
        + declarations
        + '\n[shader("compute")]\n[numthreads(1, 1, 1)]\n'
        + "void main(uint3 id : SV_DispatchThreadID) {\n"
        + f"    float4x4 m = (float4x4)0;\n    {body}\n    outp[0] = m[0][0];\n}}\n"
    )


def flat(code):
    return " ".join(code.split())


@pytest.mark.parametrize("language", SOURCES)
def test_component_writes_compute_the_source_values(tmp_path, language):
    code = translate(tmp_path, SOURCES[language], language, "slang")
    binary = compile_slang(tmp_path, code)
    outp = [0.0] * 64
    result = run_compute(tmp_path, binary, [("f", outp), ("f", [0.0] * 112)])
    assert result[0][: len(EXPECTED)] == EXPECTED


@pytest.mark.parametrize("language", SOURCES)
@pytest.mark.parametrize("target", ["opengl", "directx", "metal", "vulkan", "wgsl"])
def test_every_graphics_target_takes_the_writes(tmp_path, language, target):
    assert translate(tmp_path, SOURCES[language], language, target)


@pytest.mark.parametrize("language", BACKENDS)
@pytest.mark.parametrize(
    ("statement", "block"),
    [
        (
            "m[3].xyz = float3(1.0, 2.0, 3.0);",
            "{ vec3 cgl_matrix_value = vec3(1.0, 2.0, 3.0); m[0][3] = cgl_matrix_value.x; "
            "m[1][3] = cgl_matrix_value.y; m[2][3] = cgl_matrix_value.z; }",
        ),
        (
            "m[id.x].wx *= 2.0;",
            "{ vec2 cgl_matrix_value = vec2(2.0); m[3][id.x] *= cgl_matrix_value.x; "
            "m[0][id.x] *= cgl_matrix_value.y; }",
        ),
        (
            "m._m00_m31 = float2(1.0, 2.0);",
            "{ vec2 cgl_matrix_value = vec2(1.0, 2.0); m[0][0] = cgl_matrix_value.x; "
            "m[1][3] = cgl_matrix_value.y; }",
        ),
        (
            # The write changes the element that selects the row.
            "m[int(m[0][0])].xy = float2(1.0, 2.0);",
            "{ vec2 cgl_matrix_value = vec2(1.0, 2.0); int cgl_matrix_index = int(m[0][0]); "
            "m[0][cgl_matrix_index] = cgl_matrix_value.x; m[1][cgl_matrix_index] = cgl_matrix_value.y; }",
        ),
    ],
)
def test_statements_write_only_the_named_components(
    tmp_path, language, statement, block
):
    code = flat(translate(tmp_path, kernel(language, statement), language, "cgl"))
    if language == "slang":
        code = code.replace(
            "int cgl_matrix_index = int(m[0][0]); vec2 cgl_matrix_value = vec2(1.0, 2.0);",
            "vec2 cgl_matrix_value = vec2(1.0, 2.0); int cgl_matrix_index = int(m[0][0]);",
        )
    assert block in code
    assert "set_row" not in code


@pytest.mark.parametrize(
    ("language", "first", "second"),
    [
        # DXC evaluates the right side before the row index, slangc after it.
        ("hlsl", "cgl_matrix_value = vec4(next(n))", "cgl_matrix_index = int(next(n))"),
        (
            "slang",
            "cgl_matrix_index = int(next(n))",
            "cgl_matrix_value = vec4(next(n))",
        ),
    ],
)
def test_an_index_with_side_effects_is_evaluated_once_in_source_order(
    tmp_path, language, first, second
):
    source = kernel(
        language,
        "int n = 0; m[next(n)] = float4(next(n));",
        "int next(inout int n) { n += 1; return n; }",
    ).replace("float4(next(n))", "next(n)" if language == "hlsl" else "float4(next(n))")
    code = translate(tmp_path, source, language, "cgl")
    assert code.count("next(n)") == 2
    assert code.index(first) < code.index(second)


def test_row_major_packing_keeps_rows_and_orders_elements_by_row():
    source = kernel(
        "hlsl", "m[1].xy = float2(1.0, 2.0); m._m00_m13 = float2(3.0, 4.0);"
    )
    parsed = HLSLParser(HLSLLexer(source).tokenize()).parse()
    code = flat(HLSLToCrossGLConverter(matrix_packing="row_major").generate(parsed))
    assert "m[1].xy = vec2(1.0, 2.0);" in code
    assert (
        "{ vec2 cgl_matrix_value = vec2(3.0, 4.0); m[0][0] = cgl_matrix_value.x; "
        "m[1][3] = cgl_matrix_value.y; }"
    ) in code


@pytest.mark.parametrize("language", BACKENDS)
def test_temporaries_avoid_the_names_of_the_source(tmp_path, language):
    code = translate(
        tmp_path,
        kernel(
            language,
            "float2 cgl_matrix_value = float2(1.0, 2.0); m[0].xy = cgl_matrix_value;",
        ),
        language,
        "cgl",
    )
    assert "vec2 cgl_matrix_value_ = vec2(cgl_matrix_value);" in code
    assert "m[1][0] = cgl_matrix_value_.y;" in code


@pytest.mark.parametrize(
    ("language", "refusal"),
    [("hlsl", DirectXImportRefused), ("slang", SlangImportRefused)],
)
def test_a_partial_row_write_used_as_a_value_is_still_refused(
    tmp_path, language, refusal
):
    source = kernel(
        language,
        "for (int i = 0; i < 2; m[i].xy = float2(1.0, 2.0)) { i++; }",
    )
    with pytest.raises(refusal, match="multi-component matrix swizzle"):
        translate(tmp_path, source, language, "cgl")


@pytest.mark.parametrize(
    ("statement", "block"),
    [
        (
            "m[1]++;",
            "{ vec4 cgl_matrix_value = vec4(1); m[0][1] += cgl_matrix_value.x; m[1][1] += cgl_matrix_value.y; "
            "m[2][1] += cgl_matrix_value.z; m[3][1] += cgl_matrix_value.w; }",
        ),
        (
            "--m[id.x].yx;",
            "{ vec2 cgl_matrix_value = vec2(1); m[1][id.x] -= cgl_matrix_value.x; "
            "m[0][id.x] -= cgl_matrix_value.y; }",
        ),
        (
            "m._m00_m31++;",
            "{ vec2 cgl_matrix_value = vec2(1); m[0][0] += cgl_matrix_value.x; "
            "m[1][3] += cgl_matrix_value.y; }",
        ),
        (
            # As a value, the step is the assignment m[1] += 1.
            "float4 v = ++m[1];",
            "vec4 v = cgl_hlsl_set_row_mat4(m, int(1), vec4(transpose(m)[1] + (1)));",
        ),
        ("m[1].x++;", "m[0][1]++;"),
    ],
)
def test_a_step_of_a_row_writes_to_the_matrix(tmp_path, statement, block):
    code = flat(translate(tmp_path, kernel("hlsl", statement), "hlsl", "cgl"))
    assert block in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_step_of_a_row_changes_the_matrix_in_cuda_and_hip(tmp_path, target):
    code = flat(translate(tmp_path, kernel("hlsl", "m[1]++;"), "hlsl", target))
    assert (
        "m[0].y += cgl_matrix_value.x; m[1].y += cgl_matrix_value.y; "
        "m[2].y += cgl_matrix_value.z; m[3].y += cgl_matrix_value.w;"
    ) in code
    assert "transpose(m)" not in code


@pytest.mark.parametrize(
    "statement",
    ["float4 v = m[1]++;", "for (int i = 0; i < 2; m[i].xy--) { i++; }"],
)
def test_a_postfix_step_of_a_row_inside_an_expression_is_refused(tmp_path, statement):
    with pytest.raises(DirectXImportRefused, match="postfix .* of a matrix row"):
        translate(tmp_path, kernel("hlsl", statement), "hlsl", "cgl")
