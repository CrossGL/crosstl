"""Library functions and shifts keep the sign that their result has in the source language."""

import textwrap

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code
from tools.coverage import validators

TARGETS = ["vulkan", "directx", "opengl", "wgsl", "slang"]


def _values(tmp_path, source, target, buffers, suffix, **options):
    if target == "metal":
        # Metal's own text, read back.
        path = tmp_path / f"program{suffix}"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False)
        target, suffix = "vulkan", ".metal"
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    return kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
        **options,
    )


# HLSL gives a literal in front of a shift the type of a ``uint`` count.
HLSL_SHIFTS = """
StructuredBuffer<uint> u : register(t0);
StructuredBuffer<int> i : register(t1);
StructuredBuffer<uint2> v : register(t2);
RWStructuredBuffer<int> o : register(u3);
[numthreads(1, 1, 1)] void main() {
  uint w = u[0];
  int s = i[0];
  uint2 w2 = v[0];
  o[0] = ((1 << w) - 5) / 2;
  o[1] = (1 << w) > -1;
  o[2] = ((1 << s) - 5) / 2;
  o[3] = (((1 << w2) - 5) / 2).x;
  o[4] = ((-1 >> w) / 2);
  o[5] = (((1 + 1) << w) - 9) / 2;
  o[6] = ((w > 0 ? 1 : 2) << w) - 9 > 0;
  o[7] = min(1 << w, -1);
  o[8] = (((1 << w) - 1) & s) / 2;
  o[9] = ((1u << w) - 5) / 2;
  o[10] = ~(1 << w) / 2;
  o[11] = -(1 << w) / 2;
  int t = 1;
  o[12] = ((t << w) - 5) / 2;
  o[13] = (((int)1 << w) - 5) / 2;
  o[14] = ((1 << (w + 1)) - 9) / 2;
}
"""
HLSL_BUFFERS = [("I", [1]), ("i", [3]), ("I", [0, 2]), ("i", [0] * 15)]
BIG = 2**31 - 2
HLSL_RESULTS = [
    BIG, 0, 1, BIG, 2**30 - 1, 2**31 - 3, 1, 2, 0, BIG, BIG, 2**31 - 1, -1, -1, 2**31 - 3
]  # fmt: skip


@pytest.mark.parametrize("target", TARGETS + ["metal"])
def test_a_literal_shifted_by_a_uint_is_unsigned_in_hlsl(tmp_path, target):
    found = _values(tmp_path, HLSL_SHIFTS, target, HLSL_BUFFERS, ".hlsl")
    assert list(found[3]) == HLSL_RESULTS


def test_dxc_computes_the_same_shifts(tmp_path):
    found = run_code(tmp_path, "hlsl", HLSL_SHIFTS, HLSL_BUFFERS, 1, dx_layout=True)
    assert list(found[3]) == HLSL_RESULTS


SLANG_SIGNS = """
StructuredBuffer<float> f;
StructuredBuffer<float2> v;
StructuredBuffer<int> n;
RWStructuredBuffer<int> o;
RWStructuredBuffer<float> r;
int h(float x) { return sign(x) * 3 / 2; }
[shader("compute")] [numthreads(1, 1, 1)] void main() {
  let s = sign(f[0]);
  var q = sign(v[0]);
  o[0] = sign(f[0]) / 2;
  o[1] = (sign(v[0]) / 2).y;
  o[2] = sign(n[0]) / 2;
  o[3] = s / 2;
  o[4] = (sign(f[0]) - 2) / 2;
  o[5] = sign(f[0]) & 1;
  o[6] = (sign(v[0]) * 3 / 2).y;
  o[7] = 8 >> sign(v[0].x);
  o[8] = h(f[0]);
  o[9] = (sign(f[0]) - 2) % 2;
  r[0] = sign(f[0]) / 2;
  r[1] = sign(f[0]) * 0.5;
  r[2] = f[0] * sign(f[0]);
  r[3] = sign(f[0]) / 2.0;
  r[4] = max(sign(f[0]), 0);
  r[5] = lerp(1.0, 2.0, sign(-f[0]));
  r[6] = (q / 2).y;
  r[7] = (sign(f[0]) * 3 + n[0]) / 3;
  r[8] = -sign(f[0]) * 3 / 2 + f[0];
}
"""
SLANG_BUFFERS = [
    ("f", [-7.5]),
    ("f", [3.0, -2.0]),
    ("i", [-5]),
    ("i", [9] * 10),
    ("f", [9.0] * 9),
]
SLANG_RESULTS = [
    [0, 0, 0, 0, -1, 1, -1, 4, -1, -1],
    [0.0, -0.5, 7.5, -0.5, 0.0, 2.0, 0.0, -2.0, -6.5],
]


@pytest.mark.parametrize("target", TARGETS + ["metal"])
def test_slangs_sign_is_an_integer(tmp_path, target):
    found = _values(tmp_path, SLANG_SIGNS, target, SLANG_BUFFERS, ".slang")
    assert [list(values) for values in found[3:]] == SLANG_RESULTS


def test_slangc_computes_the_same_signs(tmp_path):
    found = run_code(tmp_path, "slang", SLANG_SIGNS, SLANG_BUFFERS, 1)
    assert [list(values) for values in found[3:]] == SLANG_RESULTS


def test_the_sign_of_a_slang_matrix_keeps_its_type(tmp_path):
    path = tmp_path / "program.slang"
    path.write_text("""
RWStructuredBuffer<float> r;
[shader("compute")] [numthreads(1, 1, 1)] void main() {
  float2x2 m = float2x2(r[0], r[1], r[2], r[3]);
  float2x2 s = sign(m);
  r[0] = s[0][1];
}
""")
    found = kernel_values(
        tmp_path,
        path.read_text(),
        "vulkan",
        [("f", [1.0, -2.0, 3.0, 4.0])],
        1,
        suffix=".slang",
    )
    assert found[0][0] == -1.0


# Section 6.15.3 of the OpenCL C specification: ``ugentype abs(gentype x)``.
OPENCL_ABS = """
__kernel void f(__global const int* a, __global const int2* v, __global const short* h, __global int* o,
                __global float* r) {
  o[0] = (abs(a[0]) - 9) / 2;
  o[1] = abs(a[0]) > -1;
  o[2] = ((abs(v[0]) - 9) / 2).y;
  o[3] = abs(a[0]) / 2;
  uint k = abs(a[0]);
  o[4] = max(abs(a[0]), k) >> 1;
  o[5] = (abs(h[0]) - 9) / 2;
  o[6] = (abs(a[0] - 3) - 9u) >> 1;
  o[7] = abs_diff(a[0], 3) - 100 > 0;
  r[0] = abs(a[1]) * 1.0f;
  r[1] = (float)(abs(a[0]) - 9);
}
"""


@pytest.mark.parametrize("target", TARGETS + ["metal"])
def test_opencls_abs_is_unsigned(tmp_path, target):
    buffers = [
        ("i", [-7, -(2**31)]),
        ("i", [3, -4]),
        ("h", [-7, 0]),
        ("i", [0] * 8),
        ("f", [0.0] * 2),
    ]
    # ``short`` widens to ``ushort`` and then to ``int``.
    options = {} if target == "slang" else {"narrow_buffer_layout": "source"}
    found = _values(tmp_path, OPENCL_ABS, target, buffers, ".cl", **options)
    assert list(found[3]) == [2**31 - 1, 0, 2**31 - 3, 3, 3, -1, 0, 1]
    assert list(found[4]) == [2.0**31, 2.0**32]


METAL_SIZES = """
#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<float> t [[texture(0)]], texture2d_ms<float> m [[texture(1)]],
              device int* o [[buffer(0)]]) {
  o[0] = (t.get_width() - 9) / 2;
  o[1] = (t.get_num_mip_levels() - 9) / 2;
  o[2] = (m.get_num_samples() - 9) / 2;
  o[3] = t.get_height() > -1;
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "wgsl", "vulkan"])
def test_metals_texture_sizes_are_unsigned(tmp_path, target):
    path = tmp_path / "program.metal"
    path.write_text(METAL_SIZES)
    code = crosstl.translate(str(path), target, format_output=False)
    if target == "vulkan":
        assert "OpSDiv" not in code
        assert code.count("OpUDiv") == 3
    else:
        number = "u32" if target == "wgsl" else "uint"
        for line in code.splitlines():
            if "/ 2" in line or "> -1" in line or "> uint(-1)" in line:
                assert f"{number}(" in line or "Width" in line, line


def test_metal_output_reads_a_texture_size_once(tmp_path):
    path = tmp_path / "program.metal"
    path.write_text(METAL_SIZES)
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "(t.get_width(uint(0)) - 9) / 2" in code
    assert "uint(int(" not in code


SCALAR_BY_VECTOR = {
    ".hlsl": (
        """
StructuredBuffer<uint> u : register(t0);
StructuredBuffer<uint2> v : register(t1);
RWStructuredBuffer<int> o : register(u2);
[shader("compute")] [numthreads(1, 1, 1)] void main() {
  uint s = u[0]; uint2 w = v[0]; int n = 3;
  BODY uint2 r = 5u << w; o[4] = r.y;
}
"""
    ),
    ".metal": (
        """
#include <metal_stdlib>
using namespace metal;
kernel void f(device const uint* u [[buffer(0)]], device const uint2* v [[buffer(1)]],
              device int* o [[buffer(2)]]) {
  uint s = u[0]; uint2 w = v[0]; int n = 3;
  BODY uint2 r = 5u << w; o[4] = r.y;
}
"""
    ),
    ".cgl": (
        """
shader S {
  compute {
    layout(local_size_x = 1) in;
    StructuredBuffer<uint> u;
    StructuredBuffer<uvec2> v;
    RWStructuredBuffer<int> o;
    void main() {
      uint s = u[0]; uvec2 w = v[0]; int n = 3;
      BODY uvec2 r = 5u << w; o[4] = r.y;
    }
  }
}
"""
    ),
}
SCALAR_BY_VECTOR[".slang"] = SCALAR_BY_VECTOR[".hlsl"]
SHIFTS = "o[0] = (s << w).y; o[1] = (n << w).x; o[2] = (1 << w).y; o[3] = (s >> w).y;"


@pytest.mark.parametrize("suffix", sorted(SCALAR_BY_VECTOR))
@pytest.mark.parametrize("target", TARGETS + ["metal"])
def test_a_number_shifted_by_a_vector_fills_every_lane(tmp_path, target, suffix):
    source = textwrap.dedent(SCALAR_BY_VECTOR[suffix]).replace("BODY", SHIFTS)
    buffers = [("I", [9]), ("I", [1, 2]), ("i", [0] * 5)]
    found = _values(tmp_path, source, target, buffers, suffix)
    assert list(found[2]) == [36, 6, 4, 2, 20]


@pytest.mark.parametrize(
    "value",
    [
        "int((imageAtomicAdd(um, ivec2(0), 1u) - 3) / 2)",
        "1 << imageAtomicAdd(um, ivec2(0), 1u)",
        "(imageAtomicMax(im, ivec2(0), 1) - 3) / 2",
        "int(imageAtomicExchange(um, ivec2(0), 4u) % 3)",
        "int(imageAtomicCompSwap(um, ivec2(0), 4u, 6u) + o[1] / 2)",
    ],
)
def test_an_image_atomic_has_the_type_of_the_texel_in_opengl(tmp_path, value):
    path = tmp_path / "program.comp"
    path.write_text(f"""#version 460
layout(local_size_x = 1) in;
layout(r32ui, binding = 0) uniform uimage2D um;
layout(r32i, binding = 1) uniform iimage2D im;
layout(std430, binding = 2) buffer O {{ int o[]; }};
void main() {{ o[0] = {value}; }}
""")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute", target="opengl")
        assert verdict.accepted, verdict.log
