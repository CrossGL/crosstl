"""Metal output keeps the IEEE floating-point rule of CUDA, HIP and OpenCL C under Metal's default fast math.

See crosstl/translator/codegen/metal_safe_math.py and the fp_ieee family of rule_table.py. Execution evidence: the
conformance cells c_sin, u_sinf, u_atan2f_zero and u_fmodf_sign on metal-apple under the relaxed configuration.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_safe_math import (
    METAL_SAFE_MATH_PRAGMA,
    precise_namespace_eligible,
)
from crosstl.translator.semantics import apply_rule_carrying
from crosstl.translator.semantics.rule_table import (
    FP_IEEE,
    TARGET_ENTRIES,
    source_families,
)
from crosstl.translator.source_registry import SOURCE_REGISTRY, register_default_sources

CUDA = """__global__ void k(const float *a, float *o) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    o[i] = sinf(a[i]) + fmodf(a[i], 3.0f) + atan2f(a[i], a[i + 1]) + fmaxf(a[i], a[i + 2]);
}
"""

CROSSGL = """#pragma cgl_rules(fp_ieee)
shader S {
    half f(half x) { return sin(x); }
    float g(float x, int n) { return sin(x) + float(max(n, 2)); }
    compute {
        void main() { }
    }
}
"""

OPENCL = """__kernel void k(__global const float *a, __global float *o) {
    size_t i = get_global_id(0);
    o[i] = sin(a[i]) * sqrt(a[i]);
}
"""

GLSL = """#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer A { float a[]; };
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = sin(a[i]);
}
"""

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    o[i] = sin(a[i]);
}
"""


def _translate(tmp_path, name, text, backend):
    path = tmp_path / name
    path.write_text(text)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _body(code):
    return code.split("kernel void", 1)[1]


def test_cuda_hip_and_opencl_define_fp_ieee_and_every_target_discharges_it():
    for source in ("cuda", "hip", "opencl"):
        assert FP_IEEE in source_families(source), source
    for source in ("metal", "directx", "opengl", "vulkan"):
        assert FP_IEEE not in source_families(source), source
    assert TARGET_ENTRIES[(FP_IEEE, "metal")].kind == "polyfill"
    assert TARGET_ENTRIES[(FP_IEEE, "directx")].configuration == "dxc -Gis"


def test_cuda_to_metal_selects_safe_math_and_precise_functions(tmp_path):
    metal = _translate(tmp_path, "k.cu", CUDA, "metal")

    assert metal.lstrip().startswith(
        METAL_SAFE_MATH_PRAGMA + "\n#include <metal_stdlib>"
    )
    body = _body(metal)
    for name in ("fmod", "atan2", "fmax"):
        assert f"metal::precise::{name}(" in body, name
    # precise::sin is bounded at 4 ulp; CUDA's 2 ulp sinf is carried by the libm rule's helper.
    assert "cgl_rule_libm_sin(" in body and "metal::precise::sin(" not in body


def test_half_and_integer_operands_keep_the_plain_call(tmp_path):
    metal = _translate(tmp_path, "k.cgl", CROSSGL, "metal")

    assert METAL_SAFE_MATH_PRAGMA in metal
    # metal::precise declares float overloads only.
    assert "half f(half x) {\n    return sin(x);" in metal
    assert "metal::precise::sin(x) + float(max(n, 2))" in metal


def test_metal_half_rounding_survives_widening_under_fast_math(tmp_path):
    # m_half_mul loses both binary16 rounding points on Apple under -ffast-math.
    source = METAL.replace(
        "o[i] = sin(a[i]);",
        "half h = half(a[i]); h = h * half(3.0h); o[i] = float(h);",
    )
    metal = _translate(tmp_path, "product.metal", source, "metal")

    body = _body(metal).split("{", 1)[1]
    assert body.lstrip().startswith(METAL_SAFE_MATH_PRAGMA)
    assert metal.count(METAL_SAFE_MATH_PRAGMA) == 1
    assert "half h = half(a[i]);" in body
    assert "h = h * half(" in body
    assert "o[i] = float(h);" in body


def test_metal_half_rounding_scope_follows_the_converting_function(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
half narrow(float x) { return half(x); }
float widen(half x) { return float(x); }
float2 quantize(float2 x) { half2 y = half2(x); return float2(y * y); }
float ordinary(float x) { return sin(x); }
kernel void k(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    o[i] = ordinary(quantize(float2(a[i])).x + widen(narrow(a[i])));
}
"""
    metal = _translate(tmp_path, "scope.metal", source, "metal")

    assert metal.count(METAL_SAFE_MATH_PRAGMA) == 1
    assert f"float2 quantize(float2 x) {{\n    {METAL_SAFE_MATH_PRAGMA}" in metal
    assert "float ordinary(float x) {\n    return sin(x);" in metal
    assert METAL_SAFE_MATH_PRAGMA not in _body(metal)


def test_metal_half_storage_keeps_float_computation_in_the_selected_mode(tmp_path):
    # Candle affine widens its inputs first. Its half output is already a
    # storage boundary, so no half intermediate is observable as a float.
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device const half* a [[buffer(0)]], device half* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    float value = float(a[i]) * 1.25f;
    o[i] = half(value);
}
"""
    metal = _translate(tmp_path, "storage.metal", source, "metal")

    assert "float(a[i])" in metal and "half(value)" in metal
    assert METAL_SAFE_MATH_PRAGMA not in metal


def test_metal_half_rounding_tracks_composite_vector_conversions(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
              device const half* b [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    half2 y = half2(b[i], a[i]);
    half2 product = y * y;
    float2 value = float2(a[i], product.y);
    o[i] = value.x + value.y;
}
"""
    metal = _translate(tmp_path, "composite.metal", source, "metal")

    assert METAL_SAFE_MATH_PRAGMA in _body(metal)
    assert "half2 y = half2(b[i], a[i]);" in metal
    assert "float2 value = float2(a[i], product.y);" in metal


def test_metal_half_rounding_reuses_program_safe_math(tmp_path):
    source = CROSSGL.replace(
        "return sin(x) + float(max(n, 2));", "return float(half(x));"
    )
    metal = _translate(tmp_path, "global.cgl", source, "metal")

    assert metal.lstrip().startswith(METAL_SAFE_MATH_PRAGMA)
    assert metal.count(METAL_SAFE_MATH_PRAGMA) == 1
    assert "return float(half(x));" in metal


def test_opencl_to_metal_selects_safe_math(tmp_path):
    metal = _translate(tmp_path, "k.cl", OPENCL, "metal")

    assert METAL_SAFE_MATH_PRAGMA in metal
    body = _body(metal)
    assert "cgl_rule_libm_sin(" in body and "metal::precise::sqrt(" in body


@pytest.mark.parametrize(
    ("name", "text"), [("k.comp", GLSL), ("k.metal", METAL)], ids=["glsl", "metal"]
)
def test_sources_without_fp_ieee_keep_plain_metal_calls(tmp_path, name, text):
    metal = _translate(tmp_path, name, text, "metal")

    assert "math_mode" not in metal
    assert "metal::precise::" not in metal
    assert "sin(" in _body(metal)


def test_the_crossgl_of_a_cuda_program_carries_fp_ieee(tmp_path):
    crossgl = _translate(tmp_path, "k.cu", CUDA, "cgl")

    # The pragma lists every rule family CUDA defines.
    assert crossgl.startswith("#pragma cgl_rules(fp_ieee, libm, round_away)\n")
    saved = tmp_path / "saved.cgl"
    saved.write_text(crossgl)
    carried = crosstl.translate(str(saved), backend="metal", format_output=False)
    direct = _translate(tmp_path, "k.cu", CUDA, "metal")
    # The direct route also reorders the entry's parameters; the math is the same.
    for metal in (carried, direct):
        assert metal.lstrip().startswith(METAL_SAFE_MATH_PRAGMA)
    assert _body(carried).split("{", 1)[1] == _body(direct).split("{", 1)[1]


def test_native_targets_record_the_configuration_they_rely_on():
    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "#pragma cgl_rules(fp_ieee)\nshader S { compute { void main() { } } }\n"
    )
    report = apply_rule_carrying(program, "cgl", "directx")

    assert report.configurations == {"dxc -Gis"}
    assert "metal.safe_math" not in program.annotations


@pytest.mark.parametrize(
    ("name", "types", "eligible"),
    [
        ("sin", ["float"], True),
        ("fmod", ["float3", "float3"], True),
        ("clamp", ["float4", "float4", "float4"], True),
        ("sin", ["half"], False),
        ("max", ["int", "int"], False),
        ("max", ["float3", "float"], False),
        ("ldexp", ["float", "int"], False),
        ("mix", ["float", "float", "float"], False),
        ("sin", [], False),
    ],
)
def test_precise_namespace_needs_one_binary32_type(name, types, eligible):
    assert precise_namespace_eligible(name, types) is eligible


def _metal_compiler():
    if not shutil.which("xcrun"):
        return False
    probe = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True)
    return probe.returncode == 0


@pytest.mark.parametrize("option", ["-ffast-math", "-fno-fast-math"])
def test_safe_math_output_compiles_in_either_math_mode(tmp_path, option):
    if not _metal_compiler():
        pytest.skip("the Metal compiler is not available")
    source = tmp_path / "k.metal"
    source.write_text(_translate(tmp_path, "k.cu", CUDA, "metal"))
    result = subprocess.run(
        ["xcrun", "metal", "-c", str(source), "-o", str(tmp_path / "k.air"), option],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
