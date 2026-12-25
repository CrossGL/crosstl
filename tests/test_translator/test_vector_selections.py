"""``condition ? a : b`` and ``select`` on a boolean vector pick each component by its own lane."""

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {
    "opengl": "glsl",
    "gles": "gles",
    "webgl": "webgl",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
    "rust": "rust",
}
BODIES = {
    "same-type": "float3 a = n > 0 ? n : -n; return a.xyzz;",
    "scalar-literals": "float3 a = n > 0 ? 1 : 0; return a.xyzz;",
    "repeated-scalar": "float3 a = k > 1 ? n : 0.5; return a.xyzz;",
    "integer-value": "float3 a = n > 0 ? k : n; return a.xyzz;",
    "integers": "int3 a = n > 0 ? 1 : k; return a.xyzz;",
    "unsigned": "uint3 a = n > 0 ? uint3(k) : 1; return a.xyzz;",
    "booleans": "bool3 a = n > 0 ? k > 1 : n < 3; return a.xyzz;",
    "integer-condition": "float3 a = k ? n : 1; return a.xyzz;",
    "nested": "float3 a = n > 0 ? (n > 1 ? 1 : n) : 0; return a.xyzz;",
    "operand": "return dot(n > 0 ? n : 0, n) + (k.x > 1 ? 1 : 0.5);",
    "swizzled": "return (n.xy > 0 ? n.xy : 1).xyxy;",
    "select": "return select(n > 0, n, 0.0).xyzz + select(k > 1, 1u, uint3(k)).xyzz;",
    "select-scalars": "float3 a = select(n > 0, 1, 0); return a.xyzz;",
}


def translate(tmp_path, body, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        "float4 main(float3 n : N, nointerpolation int3 k : K) : SV_Target {\n"
        f"    {body}\n}}\n"
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
@pytest.mark.parametrize("body", BODIES)
def test_selections_are_accepted(tmp_path, body, backend):
    generated = translate(tmp_path, BODIES[body], backend)
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    ("backend", "body", "expected"),
    [
        (
            "opengl",
            "repeated-scalar",
            "crossgl_select_vec3_bvec3(vec3(0.5), n, greaterThan(k, ivec3(1)))",
        ),
        ("opengl", "operand", "crossgl_select_bits_float((k.x > 1), 1, 0.5)"),
        (
            "wgsl",
            "repeated-scalar",
            "select(vec3<f32>(0.5), n, (k > vec3<i32>(1)))",
        ),
        ("wgsl", "scalar-literals", "select(vec3<i32>(0), vec3<i32>(1), "),
        ("wgsl", "select-scalars", "select(vec3<i32>(0), vec3<i32>(1), "),
        (
            "metal",
            "scalar-literals",
            "float3 a = float3(select(int3(0), int3(1), n > 0));",
        ),
        ("metal", "integer-condition", "select(float3(1.0), n, k != int3(0))"),
        ("metal", "same-type", "select(-n, n, n > 0)"),
        ("metal", "booleans", "n > 0 ? k > 1 : n < 3"),
        ("metal", "select", "+ float4(select(uint3(k), uint3(1u), k > 1).xyzz)"),
        # HLSL 2021 takes a scalar condition only in front of ``?``.
        (
            "directx",
            "scalar-literals",
            "select((n > 0), int3(1, 1, 1), int3(0, 0, 0))",
        ),
    ],
)
def test_values_have_the_width_of_the_condition(tmp_path, backend, body, expected):
    assert expected in translate(tmp_path, BODIES[body], backend)


@pytest.mark.parametrize("backend", ["cuda", "hip", "mojo"])
def test_kernels_repeat_scalar_values(tmp_path, backend):
    path = tmp_path / "kernel.hlsl"
    path.write_text(
        "RWStructuredBuffer<float3> n : register(u0);\n"
        "[numthreads(1, 1, 1)]\n"
        "void main() { float3 v = n[0]; n[1] = v > 0 ? 0.5 : v; }\n"
    )
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    repeated = {
        "mojo": "SIMD[DType.float32, 4](0.5, 0.5, 0.5, 0.0)",
    }.get(backend, "make_float3(0.5f, 0.5f, 0.5f)")
    assert repeated in generated


def test_a_function_named_select_is_called(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text(
        "shader s { vec3 select(float a, vec3 b, bvec3 c) { return b * a; }\n"
        "fragment { vec4 main(vec3 n @ N) @ gl_FragColor {\n"
        "return vec4(select(2.0, n, n > vec3(0.0)), 1.0); } } }\n"
    )
    generated = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "vec3<f32>(2.0)" not in generated
