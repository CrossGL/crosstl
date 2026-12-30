"""Module-scope constants that a function of the program computes, which no target has as constants."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HLSL_LIKE = """
static const float K = 2.0;
struct Pair { float2 v; int n; };
float2 turned(float a, float b) { return float2(b * K, a); }
Pair paired(float a) { Pair p; p.v = turned(a, sqrt(16.0)); p.n = int(a); return p; }
static const float2 C = turned(1.0, 3.0);
static const float2 D = C + 1.0;
static const float T[2] = { D.x, turned(1, 2).y };
static const Pair P = paired(5.0);
static const int SIZE = 3;
float helper() { return C.x + T[0]; }
"""
BODY = """
    float sized[SIZE]; sized[2] = P.v.x;
    o[0] = C.x; o[1] = D.y; o[2] = T[0]; o[3] = T[1]; o[4] = sized[2]; o[5] = P.v.y + float(P.n); o[6] = helper();
"""
SOURCES = {
    ".hlsl": (
        f"RWStructuredBuffer<float> o : register(u0); {HLSL_LIKE} [numthreads(1, 1, 1)] void main() {{ {BODY} }}"
    ),
    ".slang": (
        f"""[[vk::binding(0)]] RWStructuredBuffer<float> o; {HLSL_LIKE}
        [shader("compute")] [numthreads(1, 1, 1)] void main() {{ {BODY} }}"""
    ),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + re.sub(
            r"static const (?=\w+ \w+(?:\[2\])? =)", "constant ", HLSL_LIKE
        ).replace("sqrt(16.0)", "4.0")
        + f"kernel void run(device float* o [[buffer(0)]]) {{ {BODY} }}"
    ),
    ".cu": (
        """struct Pair { float x; float y; int n; };
        constexpr Pair turned(float a, float b) { return Pair{b * 2.0f, a, 5}; }
        constexpr Pair C = turned(1.0f, 3.0f);
        constexpr float T[2] = { C.x + 1, turned(1, 2).y };
        constexpr Pair P = turned(5.0f, 4.0f);
        __device__ float helper() { return C.x + T[0]; }
        extern "C" __global__ void run(float* o) {
            o[0] = C.x; o[1] = C.y + 1; o[2] = T[0]; o[3] = T[1]; o[4] = P.x; o[5] = P.y + P.n; o[6] = helper();
        }"""
    ),
    ".cgl": (
        """shader Constants {
        const float K = 2.0;
        struct Pair { vec2 v; int n; };
        vec2 turned(float a, float b) { return vec2(b * K, a); }
        Pair paired(float a) { Pair p; p.v = turned(a, 4.0); p.n = int(a); return p; }
        const vec2 C = turned(1.0, 3.0);
        const vec2 D = C + vec2(1.0);
        const Pair P = paired(5.0);
        float helper() { return C.x + D.x; }
        RWStructuredBuffer<float> o;
        compute { void main() {
            o[0] = C.x; o[1] = D.y; o[2] = D.x; o[3] = 1.0; o[4] = P.v.x; o[5] = P.v.y + float(P.n); o[6] = helper();
        } }
    }"""
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_functions_compute_constants(tmp_path, suffix, target):
    buffers = [("f", [0.0] * 7)]
    (values,) = kernel_values(
        tmp_path, SOURCES[suffix], target, buffers, 1, suffix=suffix
    )
    assert values == [6.0, 2.0, 7.0, 1.0, 8.0, 10.0, 13.0]


BUILT_IN = """shader BuiltIn {
    const mat2 M = mat2(1.0, 2.0, 3.0, 5.0);
    const mat2 I = inverse(M);
    const float E = determinant(M);
    const int BITS = bitCount(255) + findMSB(255);
    const uint PACKED = packUnorm4x8(vec4(1.0, 0.0, 0.0, 1.0));
    const vec3 R = reflect(vec3(1.0, -1.0, 0.0), vec3(0.0, 1.0, 0.0));
    const vec2 L = ldexp(vec2(1.0, 3.0), ivec2(1, 2));
    struct Frame { vec3 normal; float scale; };
    const Frame F = Frame(cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)), mix(1.0, 3.0, 0.5));
    RWStructuredBuffer<float> o;
    compute { void main() {
        o[0] = I[0].x; o[1] = E; o[2] = float(BITS); o[3] = float(PACKED >> 24u); o[4] = R.y; o[5] = L.y;
        o[6] = F.normal.z + F.scale;
    } }
}"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_built_in_functions_compute_constants(tmp_path, target):
    buffers = [("f", [0.0] * 7)]
    (values,) = kernel_values(tmp_path, BUILT_IN, target, buffers, 1, suffix=".cgl")
    assert values == pytest.approx([-5.0, -1.0, 15.0, 255.0, 1.0, 12.0, 3.0])


def test_metal_sets_them_after_the_functions(tmp_path):
    path = tmp_path / "constants.cgl"
    path.write_text(SOURCES[".cgl"])
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert code.index("float2 turned(") < code.index("= turned(1.0, 3.0)")
    assert "constant float K = 2.0;" in code


def test_a_constant_that_a_size_names_stays_one(tmp_path):
    path = tmp_path / "sizes.cgl"
    path.write_text("""shader Sizes {
        int half_of(int n) { return n / 2; }
        const int N = half_of(8);
        RWStructuredBuffer<float> o;
        compute { void main() { float a[N]; a[0] = 1.0; o[0] = a[0]; } }
    }""")
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "const int N = 4;" in code


def test_metal_arrays_of_computed_values_are_set_in_the_entry_point(tmp_path):
    path = tmp_path / "arrays.cgl"
    path.write_text("""shader Arrays {
        const float WAVE[2] = {cos(1.0), 1.0};
        const vec2 TABLE[2] = {vec2(1.0, 2.0), vec2(float(3), 4.0)};
        float second() { return WAVE[1]; }
        RWStructuredBuffer<float> o;
        compute { void main() { o[0] = WAVE[0] + TABLE[1].x; o[1] = second(); } }
    }""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert re.search(r"constant float2 TABLE\[2\] = ", code)
    # Metal has no program-scope constant that a function computes.
    assert re.search(r"\bfloat WAVE\[2\] = \{\s*cos\(1\.0\),\s*1\.0\s*\};", code)
    assert "constant float WAVE" not in code
    assert "second(thread float (&WAVE)[2])" in code


PASSED_ARRAYS = """shader PassedArrays {
    float total(float a[2]) { return a[0] * 10.0 + a[1]; }
    const float X = total(float[2](1.0, 2.0));
    const float Y = X * 2.0;
    const float Z = total(float[2](Y, 3.0)) + X;
    RWStructuredBuffer<float> o;
    compute { void main() { o[0] = X; o[1] = Y; o[2] = Z; } }
}"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constants_of_functions_that_take_arrays(tmp_path, target):
    buffers = [("f", [0.0] * 3)]
    (values,) = kernel_values(
        tmp_path, PASSED_ARRAYS, target, buffers, 1, suffix=".cgl"
    )
    assert values == [12.0, 24.0, 255.0]


def test_metal_builds_the_arrays_in_the_entry_point(tmp_path):
    path = tmp_path / "arrays.cgl"
    path.write_text(PASSED_ARRAYS)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert code.index("X = total(") < code.index("Y = X * 2.0") < code.index("Z = ")
    assert "total(float[2]" not in code
