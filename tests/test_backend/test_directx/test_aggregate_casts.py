"""HLSL casts to array and struct types.

HLSL stores a scalar in every element: ``(float[3])x`` is ``{x, x, x}``. The importer wrote ``float[3](x)``, which
CrossGL reads as ``{x, 0, 0}``.
"""

import shutil

import pytest

import crosstl
from crosstl.backend.import_refusals import DirectXImportRefused
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """
struct Pair {{ float a; float2 b[2]; }};
#define COUNT 3
RWStructuredBuffer<float> value : register(u0);
RWStructuredBuffer<float> outp : register(u1);
float next(inout float x) {{ x += 1.0; return x; }}
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float x = value[tid.x];
    float3 v = float3(x, 2.5, 3.5);
    int k = int(x) + 2;
{body}
}}
"""
CASTS = """
    float a[3] = (float[3])x;
    float n[COUNT] = (float[COUNT])(x * 2.0);
    float g[2][2] = (float[2][2])k;
    float2 c[2] = (float2[2])x;
    Pair p = (Pair)x;
    Pair q[2] = (Pair[2])k;
    float e[3] = (float[3])v;
    int h[3] = (int[3])e;
    float z[3] = (float[3])0;
    float one[2] = (float[2])1;
    Pair same = (Pair)p;
    outp[tid.x] = a[0] + a[2] * 2.0 + n[2] * 4.0 + g[1][1] * 8.0 + c[1].y * 16.0 + p.b[1].y * 32.0
        + q[1].b[0].x * 64.0 + e[2] * 128.0 + float(h[2]) * 256.0 + z[1] + one[1] * 1024.0 + same.b[0].x * 2048.0;
"""
RUNS = {
    "directx": ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-spirv"],
    "opengl": ["glslangValidator", "--target-env", "vulkan1.1", "-S", "comp"],
}


def _translate(tmp_path, body, backend="cgl"):
    path = tmp_path / "program.hlsl"
    path.write_text(SOURCE.format(body=body), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _expected(x):
    k = int(x) + 2
    total = x + x * 2 + x * 8 + k * 8 + x * 16 + x * 32 + k * 64 + 3.5 * 128 + 3 * 256
    return total + 1024 + x * 2048


def test_a_named_size_is_resolved(tmp_path):
    body = "    const float a[SIZE] = (float[SIZE])x; outp[0] = a[1];"
    path = tmp_path / "program.hlsl"
    source = "static const uint SIZE = 2;" + SOURCE.format(body=body)
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "= float[2](x, x);" in code, code


def test_every_element_is_written(tmp_path):
    code = _translate(tmp_path, CASTS)
    for text in (
        "float a[3] = float[3](x, x, x);",
        "float[2][2](float[2](float(k), float(k)), float[2](float(k), float(k)))",
        "vec2 c[2] = vec2[2](vec2(x), vec2(x));",
        "Pair p = Pair(x, vec2[2](vec2(x), vec2(x)));",
        "float e[3] = float[3](v[0], v[1], v[2]);",
        "int h[3] = int[3](int(e[0]), int(e[1]), int(e[2]));",
        "float z[3] = float[3](0);",
        "Pair same = p;",
    ):
        assert text in code, code


def _run(tmp_path, code, backend, values):
    command = RUNS[backend]
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    shader, binary = tmp_path / "target.txt", tmp_path / "target.spv"
    shader.write_text(code, encoding="utf-8")
    if backend == "directx":
        command = [*command, "-fspv-target-env=vulkan1.1", str(shader), "-Fo"]
    else:
        command = [*command, str(shader), "-o"]
    run_tool([*command, str(binary)])
    buffers = [("f", values), ("f", [0.0] * len(values))]
    return run_compute(tmp_path, binary, buffers)[1]


@pytest.mark.parametrize("backend", list(RUNS))
def test_the_casts_compute_the_hlsl_values(tmp_path, backend):
    values = [1.0, 2.0, 5.5]
    result = _run(tmp_path, _translate(tmp_path, CASTS, backend), backend, values)
    assert result == [_expected(x) for x in values]


@pytest.mark.parametrize(
    "body",
    [
        "    float a[3] = (float[3])next(x); outp[0] = a[1];",
        "    float a[2] = (float[2])k++; outp[0] = a[1];",
        "    float b[2][2] = {1, 2, 3, 4}; float a[4] = (float[4])b; outp[0] = a[1];",
    ],
    ids=["call", "increment", "nested-array"],
)
def test_an_operand_that_cannot_be_repeated_is_refused(tmp_path, body):
    with pytest.raises(DirectXImportRefused, match=r"HLSL cast to 'float\[\d\]'"):
        _translate(tmp_path, body)


TEMPLATE_BODY = """
    Stack<float> s = (Stack<float>)0;
    s.v[1] = x;
    Stack<float2> t = (Stack<float2>)x;
    Holder h = (Holder)0;
    outp[tid.x] = s.v[1] + t.v[3].y + h.s.v[2] + h.b;
"""


def _translate_templates(tmp_path, backend):
    path = tmp_path / "program.hlsl"
    declarations = (
        "template<typename T> struct Stack { T v[4]; uint n; };\n"
        "struct Holder { Stack<int> s; float b; };\n"
    )
    path.write_text(declarations + SOURCE.format(body=TEMPLATE_BODY), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_an_instance_of_a_struct_template_is_filled(tmp_path):
    text = _translate_templates(tmp_path, "cgl")
    assert "Stack<float> s = Stack<float>(float[4](" in text
    assert "vec2(x)" in text
    assert "Holder h = Holder(Stack<int>(int[4](" in text


@pytest.mark.parametrize("backend", list(RUNS))
def test_struct_template_casts_compute_the_hlsl_values(tmp_path, backend):
    values = [0.5, 3.0]
    result = _run(tmp_path, _translate_templates(tmp_path, backend), backend, values)
    assert result == [2 * x for x in values]
