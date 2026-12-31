"""Inputs, outputs, locals and uniform structures of single stages that a target's compiler refused."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

LANGUAGES = {"directx": "hlsl", "slang": "slang", "vulkan": "spirv"}
PROGRAMS = {
    # The output calls ``mul``, ``frac``, ``asuint`` and ``rsqrt``.
    "names.frag": (
        """#version 450
layout(location = 0) in vec2 uv; layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform U { mat2 m; };
void main() {
    float mul = fract(uv.x); float frac = fract(uv.y) + mul; uint asuint = floatBitsToUint(frac);
    vec2 rsqrt = m * uv; color = vec4(rsqrt, mul, uintBitsToFloat(asuint)) + inversesqrt(frac);
}""",
        ("directx", "slang"),
    ),
    "one_structure.cgl": (
        """shader s {
    struct V { vec4 color @ location(0); vec2 uv @ location(1); };
    fragment { V main(V v) { v.color = v.color * v.uv.x; return v; } }
}""",
        ("directx", "slang"),
    ),
    "reserved_names.cgl": (
        """shader s {
    struct V { vec4 color @ location(0); vec2 uv @ location(1); };
    struct V_input { float scale; };
    fragment {
        V main(V v) {
            V_input v_given = V_input(v.uv.x);
            float v_given1 = v.uv.y;
            v.color = v.color * v_given.scale + v_given1;
            return v;
        }
    }
}""",
        ("directx", "slang"),
    ),
    # dxc's validator: "Interpolation mode for PS input position must be linear_noperspective_centroid".
    "conservative_depth.frag": (
        """#version 450
layout(depth_greater) out float gl_FragDepth; layout(location = 0) out vec4 color;
void main() { color = gl_FragCoord; gl_FragDepth = gl_FragCoord.z + 0.1; }""",
        ("directx",),
    ),
    # slangc takes one of the two qualifiers.
    "linear_centroid.frag": (
        """#version 450
layout(location = 0) noperspective centroid in vec2 a; layout(location = 1) noperspective sample in vec2 b;
layout(location = 0) out vec4 color;
void main() { color = vec4(a, b); }""",
        ("slang",),
    ),
    # A block may not be the element of an array.
    "uniforms.cgl": (
        """shader s {
    struct L { vec3 d; float e; };
    uniform L one; uniform L many[4];
    fragment { vec4 main() @ gl_FragColor { return vec4(one.d, many[2].e); } }
}""",
        ("vulkan",),
    ),
}


@pytest.mark.parametrize(
    "name, target",
    [(name, target) for name, (_, targets) in PROGRAMS.items() for target in targets],
)
def test_the_stage_is_valid(tmp_path, name, target):
    path = tmp_path / name
    path.write_text(PROGRAMS[name][0], encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    if name == "reserved_names.cgl":
        assert "V_input1 v_given2" in code
        assert "v_given2.color" in code and "v_given2.uv" in code
        assert "v_given.scale" in code and "v_given1" in code
    language = LANGUAGES[target]
    if not validators.missing(language):
        result = validators.validate(language, code, "fragment")
        assert result.accepted, result.log + code


def test_hlsl_returns_arrays_of_arrays(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { float o[]; };
struct S { float v[2][3]; };
struct T { float w[3]; float k; };
float[2][3] table(float x) { float r[2][3]; for (int i = 0; i < 6; i++) r[i / 3][i % 3] = x + i; return r; }
float[3] row(float x) { o[4] += 1.0; return float[3](x, x + 1, x + 2); }
void main() {
    S s = S(table(o[0])); T t = T(row(2.0), 8.0); float q[2][3] = table(3.0);
    o[1] = s.v[1][2]; o[2] = t.w[1] + t.k; o[3] = q[0][2];
}"""
    buffers = [("f", [10.0, 0, 0, 0, 0])]
    result = kernel_values(tmp_path, source, "directx", buffers, 1, suffix=".comp")
    assert result == [[10.0, 15.0, 11.0, 5.0, 1.0]]


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
def test_products_of_64_bit_integers_are_exact(tmp_path, target):
    source = """RWStructuredBuffer<int64_t> o : register(u0);
[numthreads(1, 1, 1)] void main() { int64_t3 a = int64_t3(3, 5, 1) + o[1]; o[0] = dot(a, a); }"""
    buffers = [("q", [0, 1 << 28])]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".hlsl")
    big = 1 << 28
    assert result[0][0] == (big + 3) ** 2 + (big + 5) ** 2 + (big + 1) ** 2
