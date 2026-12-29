"""Forms of the Metal shaders that MaterialX writes for the 3D tools that use it."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}

# A structure declared in one that has functions, which it takes, returns and passes on by reference.
NESTED = _HEADER + """
struct Context {
  Context(float scale) : scale(scale) {}
  struct Data { // the parameters; of one lobe
    float3 F0; float exponent;
  };
  float half_of(float x, Data fd) { return x * float(fd.exponent) * fd.F0.y; }
  void grow(thread Data& fd, float by) { fd.exponent += by; }
  Data make(float e) { Data fd; fd.F0 = float3(1, 2, 3); fd.exponent = e; return fd; }
  float scale;
  float run(float x) { Data d = make(x); grow(d, 1.0); Data e = {float3(4), 5.0}; return half_of(x, d) * scale + e.F0.x; }
};
kernel void k(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  Context context {2.0};
  o[id] = context.run(float(id));
}
"""

# A constructor that copies the elements of array parameters into array members.
ARRAYS = _HEADER + """
struct Light { float4 color; int type; };
struct Lights { Light list[3]; float w[2]; };
struct Context {
  Context(float s, constant Light list[3], constant float w[2])
      : s(s), list{list[0], list[1], list[2]}, w{w[0], w[1]} {}
  float s; Light list[3]; float w[2];
  float sum(int i) { return list[i].color.y * s + w[1] + list[i].type; }
};
kernel void k(constant Lights& l [[buffer(0)]], device float* o [[buffer(1)]], uint id [[thread_position_in_grid]]) {
  Context context {2.0, l.list, l.w};
  o[id] = context.sum(id);
}
"""

# Overloads that only the type of a built-in call or of a member tells apart, and a template given members.
OVERLOADS = _HEADER + """
struct Context {
  Context(float a, float4 b, float3x3 m) : a(a), b(b), m(m) {}
  float square(float x) { return x * x; }
  float2 square(float2 x) { return x * x + 1.0; }
  float3 square(float3 x) { return x * x + 2.0; }
  float3 mul(float3x3 m, float3 v) { return m * v; }
  float3 mul(float3 v, float3x3 m) { return v * m; }
  template <class T1, class T2> T1 modulo(T1 x, T2 y) { return x - y * floor(x / y); }
  float a; float4 b; float3x3 m;
  float4 run() {
    float s = square(clamp(a, 0.0, 3.0)) + square(max(b.xy, float2(1.0))).y + square(abs(b.xyz)).z;
    return modulo(b, a) + float4(s, mul(m, b.xyz).x, mul(b.xyz, m).x, square(mix(a, 1.0, 0.5)));
  }
};
kernel void k(device float* o [[buffer(0)]]) {
  Context context {o[0], float4(o[1], o[2], o[3], o[4]), float3x3(float3(1, 2, 3), float3(4, 5, 6), float3(7, 8, 9))};
  float4 r = context.run();
  o[5] = r.x; o[6] = r.y; o[7] = r.z; o[8] = r.w;
}
"""

# The results of matrix functions as arguments of functions with several overloads.
MATRICES = _HEADER + """
kernel void k(device float* o [[buffer(0)]], constant float3x3& m [[buffer(1)]]) {
  o[0] = pow(metal::determinant(m), 2.0);
  o[1] = dot(transpose(m)[0], metal::transpose(m)[1]);
  auto t = transpose(m);
  o[2] = max(t[0][1], determinant(m));
}
"""

DERIVATIVES = _HEADER + """
struct Vary { float4 p [[position]]; float2 uv; float3 n; };
template <typename T> T twice(T x) { return x + x; }
float unused(float3 n) { return length(fwidth(n)); }
fragment float4 f(Vary v [[stage_in]]) {
  float curvature = length(fwidth(v.n)) / max(length(metal::dfdx(v.uv)), 0.1);
  auto a = dfdy(v.uv);
  auto b = metal::fwidth(v.uv.x);
  return float4(curvature, pow(b, 2.0), twice(dfdx(v.uv)).x + a.x, b);
}
"""


def _close(found, expected):
    assert found == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_structures_of_a_structure_with_functions(tmp_path, target):
    (values,) = kernel_values(tmp_path, NESTED, target, [("f", [0.0] * 4)], 4)
    # (x + 1) * x * 2 * 2 + 4
    _close(values, [4.0, 12.0, 28.0, 52.0])


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
def test_constructors_that_copy_array_parameters(tmp_path, target):
    import struct

    light = lambda y, kind: struct.pack("<4fi12x", 0, y, 0, 0, kind)  # noqa: E731
    data = light(1.5, 1) + light(2.5, 2) + light(3.5, 3) + struct.pack("<2f8x", 7, 9)
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    buffers = [("I", words), ("f", [0.0] * 3)]
    values = kernel_values(tmp_path, ARRAYS, target, buffers, 3)[1]
    _close(values, [13.0, 16.0, 19.0])


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_overloads_told_apart_by_what_calls_return(tmp_path, target):
    data = [2.0, 1.0, -2.0, 3.0, 5.5, 0.0, 0.0, 0.0, 0.0]
    (values,) = kernel_values(tmp_path, OVERLOADS, target, [("f", data)], 1)
    a, b = data[0], data[1:5]
    rest = [x - a * (x // a) for x in b]
    total = 4 + (1 + 1) + (9 + 2)
    columns = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    left = sum(columns[i][0] * b[i] for i in range(3))
    right = sum(columns[0][i] * b[i] for i in range(3))
    _close(
        values[5:], [rest[0] + total, rest[1] + left, rest[2] + right, rest[3] + 2.25]
    )


@pytest.mark.parametrize("target", _LANGUAGES)
def test_types_of_matrix_functions(tmp_path, target):
    _accepted(tmp_path, MATRICES, target, "compute")


@pytest.mark.parametrize("target", _LANGUAGES)
def test_types_of_derivatives(tmp_path, target):
    _accepted(tmp_path, DERIVATIVES, target, "fragment")


def _accepted(tmp_path, source, target, stage):
    path = tmp_path / "k.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = _LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"no compiler for {target}")
    result = validators.validate(language, code, stage)
    assert result.accepted, result.log
