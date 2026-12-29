"""Specialization constants of every type, their defaults, and whether the host set them."""

import re

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator.codegen.specialization_constants import (
    SpecializationConstantError,
)
from crosstl.translator.semantics import UndeclaredFunctionError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tools.coverage import execution

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

TYPES = HEADER + """constant int N = 4;
constant int n [[function_constant(0)]];
constant float2 v [[function_constant(1)]];
constant short3 t [[function_constant(2)]];
constant uchar c [[function_constant(3)]];
constant half h [[function_constant(4)]];
constant bool2 b [[function_constant(5)]];
constant long l [[function_constant(6)]];
constant int n1 = is_function_constant_defined(n) ? n : -N;
constant float2 v1 = is_function_constant_defined(v) ? v : float2(1.5, -2);
constant short3 t1 = is_function_constant_defined(t) ? t : short3(-7);
constant uchar c1 = is_function_constant_defined(c) ? c : 200;
constant half h1 = is_function_constant_defined(h) ? h : -0.5h;
constant bool2 b1 = is_function_constant_defined(b) ? b : bool2(false, true);
constant long l1 = is_function_constant_defined(l) ? l : -5000000000;
kernel void k(device float* o [[buffer(0)]], device int* i [[buffer(1)]]) {
  o[0] = v1.x; o[1] = v1.y; o[2] = h1; o[3] = (v1 * float(n1)).y;
  i[0] = n1; i[1] = t1.x; i[2] = t1.z; i[3] = c1; i[4] = b1.x ? 1 : 0; i[5] = b1.y ? 1 : 0;
  i[6] = int(l1 / 1000); i[7] = c1 + 100;
}
"""
TYPE_VALUES = [
    [1.5, -2.0, -0.5, 8.0],
    [-4, -7, -7, 200, 0, 1, -5000000, 300],
]

FOLLOWERS = HEADER + """constant float a_ [[function_constant(0)]];
constant int b_ [[function_constant(1)]];
constant float a = is_function_constant_defined(a_) ? a_ : 1.5;
constant int b = is_function_constant_defined(b_) ? b_ : 3;
constant float twice = a * 2.0f;
constant float2 v = float2(a, float(b));
constant int3 iv = int3(b, 2, b + 1);
constant bool2 bv = bool2(b > 1, true);
constant float lone = v.y + 2.0f;
constant half2 hv = half2(half(a), 0.25h);
constant short s = short(b * 7);
constant int all = b > 2 ? iv.z * 10 : 0;
float g(float2 p) { return p.x * v.y; }
float hides(float a) { int b = 100; { float v = 7; b += int(v); } return a + v.x + float(b) + lone; }
kernel void k(device float* o [[buffer(0)]], device float* b [[buffer(1)]]) {
  o[0] = twice; o[1] = v.x + v.y; o[2] = float(iv.z); o[3] = bv.x ? 1 : 0; o[4] = lone; o[5] = g(v);
  o[6] = hv.x + hv.y; o[7] = float(s); o[8] = float(all); o[9] = hides(1000.0f); o[10] = b[0] + v.y;
}
"""
FOLLOWER_VALUES = [3.0, 4.5, 4.0, 1.0, 5.0, 4.5, 1.75, 21.0, 40.0, 1113.5, 53.0]

QUERIES = HEADER + """constant int n [[function_constant(0)]];
constant bool u [[function_constant(1)]];
constant bool w [[function_constant(2)]];
constant uchar c [[function_constant(3)]];
constant float2 v [[function_constant(4)]];
constant float d = is_function_constant_defined(n) ? float(n) * 2.0f : 5.0f;
constant bool use = is_function_constant_defined(u) && u;
constant bool keep = !is_function_constant_defined(w) || w;
kernel void k(device float* o [[buffer(0)]]) {
  o[0] = d; o[1] = use ? 1 : 0; o[2] = keep ? 1 : 0;
  if (is_function_constant_defined(c)) o[3] = c; else o[3] = 9;
  o[4] = is_function_constant_defined(v) ? v.x + v.y : -1;
}
"""


SIZES = """shader Sizes {
    const ivec2 v @constant_id(0) = ivec2(2, 3);
    const int n = v.x * v.y;
    RWStructuredBuffer<float> o @binding(0);
    shared float a[n];
    shared float b[v.y];
    compute {
        layout(local_size_x = 1) in;
        void main(uvec3 id @ gl_GlobalInvocationID) {
            a[n - 1] = 1.5;
            b[v.x] = 4.0;
            o[id.x] = a[n - 1] + b[2] + float(v.x);
        }
    }
}
"""


def _translate(tmp_path, source, target, name="kernel.metal"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _specialized(tmp_path, source, target, values, buffers):
    """The ``buffers`` after the kernel of ``source`` when the host gives the constants of ``values`` new values."""
    code = _translate(tmp_path, source, target)
    language = VALUE_TARGETS[target]
    if language:
        run_code(tmp_path, language, code, buffers, 1)
        code = execution.as_spirv(language, code)
    for identity, value in values.items():
        name = re.search(rf"OpDecorate (%\w+) SpecId {identity}\b", code).group(1)
        code, changed = re.subn(
            rf"({name} = OpSpecConstant)(?:True|False)? (%\w+)(?: \S+)?",
            (rf"\1{value} \2" if isinstance(value, bool) else rf"\1 \2 {value}"),
            code,
        )
        assert changed == 1
    return run_code(tmp_path, None, code, buffers, 1)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constants_of_every_type_have_their_defaults(tmp_path, target):
    values = kernel_values(
        tmp_path, TYPES, target, [("f", [0.0] * 4), ("i", [0] * 8)], 1
    )
    assert values == TYPE_VALUES


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constants_that_follow_others(tmp_path, target):
    """Also where a buffer, a parameter or a local has the name of a constant that one of them reads."""
    source = FOLLOWERS
    if target == "rust":
        # rust-gpu has the constants as parameters, which cannot share a name with a buffer.
        source = source.replace("float* b", "float* c").replace("b[0]", "c[0]")
    values = kernel_values(
        tmp_path, source, target, [("f", [0.0] * 11), ("f", [50.0])], 1
    )
    assert values[0] == FOLLOWER_VALUES


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_constant_that_the_host_did_not_set(tmp_path, target):
    values = kernel_values(tmp_path, QUERIES, target, [("f", [0.0] * 5)], 1)
    assert values == [[5.0, 0.0, 1.0, 9.0, -1.0]]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "slang"])
def test_the_host_sets_the_constants(tmp_path, target):
    """A vector is one constant for each lane: the first has its number, the others the ones that are free."""
    zeros = [("f", [0.0] * 4), ("i", [0] * 8)]
    values = _specialized(
        tmp_path, TYPES, target, {0: 3, 1: 0.5, 7: 0.25, 3: 9, 5: True}, zeros
    )
    assert values[0] == [0.5, 0.25, -0.5, 0.75]
    assert values[1][:6] == [3, -7, -7, 9, 1, 1]
    queried = {0: 3, 1: True, 2: False, 3: 8, 5: True, 6: True}
    values = _specialized(tmp_path, QUERIES, target, queried, [("f", [0.0] * 5)])
    assert values == [[6.0, 1.0, 0.0, 8.0, -1.0]]


def test_a_vector_in_two_constants(tmp_path):
    code = _translate(tmp_path, TYPES, "slang")
    assert "[vk::constant_id(1)] const float v1_x = 1.5;" in code
    assert "[vk::constant_id(7)] const float v1_y = -2.0;" in code
    assert "o[0] = v1_x;" in code


def test_wgsl_has_a_64_bit_integer_in_two_constants(tmp_path):
    code = _translate(tmp_path, TYPES, "wgsl")
    low, high = -5000000000 & 0xFFFFFFFF, (-5000000000 >> 32) & 0xFFFFFFFF
    assert f"override l1_low: u32 = {low}u;" in code
    assert f"override l1_high: u32 = {high}u;" in code


def test_metal_constants_keep_the_types_that_the_host_gives(tmp_path):
    source = HEADER + """constant uchar c [[function_constant(0)]];
constant short2 s [[function_constant(1)]];
constant char d_ [[function_constant(2)]];
constant int N = 3;
constant char d = is_function_constant_defined(d_) ? d_ : -N;
kernel void k(device int* o [[buffer(0)]]) { o[0] = c + s.y + d; }
"""
    code = _translate(tmp_path, source, "metal")
    assert "constant uchar c [[function_constant(0)]];" in code
    assert "constant short2 s [[function_constant(1)]];" in code
    assert "constant uint c_value = " in code and "constant int2 s_value = " in code
    assert re.search(r"constant char \w+_d \[\[function_constant\(2\)\]\];", code)
    assert re.search(
        r"constant int d = is_\w+\((\w+)\) \? int\(\1\) : int\(-3\);", code
    )


def test_metal_asks_the_same_question(tmp_path):
    code = _translate(tmp_path, QUERIES, "metal")
    assert "constant float d = is_function_constant_defined(n) ? " in code
    assert "if (is_function_constant_defined(c))" in code


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_arrays_sized_by_the_lanes_of_a_vector(tmp_path, target):
    values = kernel_values(tmp_path, SIZES, target, [("f", [0.0])], 1, suffix=".cgl")
    assert values == [[7.5]]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_an_array_is_not_sized_by_a_float(tmp_path, target):
    source = SIZES.replace(
        "ivec2 v @constant_id(0) = ivec2(2, 3)",
        "vec2 v @constant_id(0) = vec2(2.0, 3.0)",
    )
    source = source.replace("v.x * v.y", "int(v.x)").replace(
        "shared float b[v.y];", "shared float b[4];"
    )
    source = source.replace("b[v.x]", "b[2]")
    with pytest.raises(SpecializationConstantError, match="sized by 'n'"):
        _translate(tmp_path, source, target, "kernel.cgl")


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_the_host_writes_the_answer_too(tmp_path, target):
    code = _translate(tmp_path, QUERIES, target)
    assert "__constant__ bool n_is_defined;" in code
    assert "__constant__ int n;" in code


def test_only_constants_of_the_host_are_asked_about(tmp_path):
    source = (
        HEADER
        + "kernel void k(device int* o [[buffer(0)]]) { int n = 0; o[0] = is_function_constant_defined(n) ? 1 : 2; }\n"
    )
    with pytest.raises(UndeclaredFunctionError, match="is_function_constant_defined"):
        _translate(tmp_path, source, "vulkan")


def test_a_project_sets_some_of_the_constants(tmp_path):
    """The constants that the project gives a value are defined, and the others are not."""
    (tmp_path / "kernel.metal").write_text(QUERIES, encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("kernel.metal",),
        targets=("directx",),
        output_dir="out",
        specialization_constants={"n": 3},
    )
    report = translate_project(config, format_output=False).to_json()
    assert report["diagnostics"] == []
    (artifact,) = report["artifacts"]
    code = (tmp_path / artifact["path"]).read_text(encoding="utf-8")
    assert "n = 3;" in code and "n_is_defined" not in code
    assert "u_is_defined" not in code and "c_is_defined = false;" in code
