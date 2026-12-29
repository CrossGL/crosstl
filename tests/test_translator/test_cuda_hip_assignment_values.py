"""Assignments used as values in CUDA and HIP output.

``max(3, (x = y))`` called ``fmaxf`` for integers, because the type of an assignment was not known, and
``(x = 4) + w`` was refused. ``(v.yx = e).x`` wrote several statements where C++ takes one expression. The output is
plain C++ here, so the translated kernel runs on the host.
"""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
RWStructuredBuffer<float> o : register(u0);
struct Record { int3 lanes; };
void increment(inout int2 value) { value += 1; }
int2 pick(inout int index) { index = 1; return int2(5, 6); }
[numthreads(1, 1, 1)]
void compute_main() {
    int x = 1, w = 7, i = 0;
    int2 v = int2(8, 9);
    int4 q = int4(1, 2, 3, 4);
    int2 b[3];
    b[0] = 1; b[1] = 2; b[2] = 3;
    Record r;
    float2 g;
    %s
}
"""
# CUDA and HIP declare these for each integer type.
HEADERS = """
template <class T> T max(T a, T b) { return a < b ? b : a; }
template <class T> T min(T a, T b) { return b < a ? b : a; }
template <class T> T abs(T a) { return a < 0 ? -a : a; }
"""
CASES = {
    # 16777217 is the first integer that a float cannot hold.
    "max": ("o[0] = max(3, (x = 16777217)) - 16777216;", [1]),
    "min": ("o[0] = min((x = 16777217), 20000000) - 16777216;", [1]),
    "abs": ("o[0] = abs(x = -16777217) - 16777216;", [1]),
    "sum": ("o[0] = (x = 4) + w; o[1] = x;", [11, 4]),
    "compound": ("o[0] = (x += 4) * w; o[1] = x;", [35, 5]),
    "negation": ("o[0] = -(x = 4);", [-4]),
    "nested": ("o[0] = (x = (w = 5) + 1) * 2;", [12]),
    "element": ("o[0] = (b[1].x = 4) + w; o[1] = b[1].x;", [11, 4]),
    "vector": ("o[0] = ((v = int2(1, 2)) + int2(3, 4)).y;", [6]),
    "dot": ("o[0] = dot((g = float2(1, 2)), float2(3, 4));", [11]),
    "swizzle": (
        "o[0] = (v.yx = int2(1, 2)).x + w; o[1] = v.x; o[2] = v.y;",
        [8, 2, 1],
    ),
    "swizzle_chain": (
        "q.xy = (q.zw = v); o[0] = q.x; o[1] = q.y; o[2] = q.z; o[3] = q.w;",
        [8, 9, 8, 9],
    ),
    "member_swizzle": (
        "v = (r.lanes.zx = v); o[0] = r.lanes.z; o[1] = r.lanes.x; o[2] = v.y;",
        [8, 9, 9],
    ),
    "swizzle_index_once": (
        "b[2] = (b[i++].yx = int2(5, 6));"
        "o[0] = i; o[1] = b[0].x; o[2] = b[0].y; o[3] = b[1].x; o[4] = b[2].x;",
        [1, 6, 5, 2, 5],
    ),
    "loop_update": (
        "for (int m = 0; m < 3; v.yx += 1) { m++; } o[0] = v.x; o[1] = v.y;",
        [11, 12],
    ),
    "loop_update_list": (
        "for (int j = 0; j < 3; q.wx = q.xw, j++) { o[j] = q.x; }",
        [1, 4, 1],
    ),
    # DXC evaluates the call, which changes the index, before the target.
    "swizzle_value_first": (
        "v = (b[i].yx = pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;",
        [1, 5, 5],
    ),
    "swizzle_compound_value_first": (
        "v = (b[i].yx *= pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = b[1].x;",
        [1, 10, 12],
    ),
    # Source variables that have the names of the temporaries.
    "index_name_in_target": (
        "int cgl_index_0 = 1; v = (b[cgl_index_0].yx = int2(5, 6));"
        "o[0] = b[0].y; o[1] = b[1].y; o[2] = v.y;",
        [1, 5, 6],
    ),
    "index_name_in_value": (
        "int cgl_index_0 = 4, cgl_assigned_0 = 3;"
        "v = (b[i].yx = int2(cgl_index_0, cgl_assigned_0)); o[0] = b[0].y; o[1] = v.y;",
        [4, 3],
    ),
    # The call copies the swizzle in and out through the same helper.
    "inout_index_once": (
        "increment(b[i++].yx); o[0] = i; o[1] = b[0].x; o[2] = b[1].x;",
        [1, 2, 2],
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", CASES)
def test_value_of_an_assignment(tmp_path, name, backend):
    statements, expected = CASES[name]
    path = tmp_path / "program.hlsl"
    path.write_text(PROGRAM % statements, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"o": [0.0] * len(expected)})
    assert result["o"] == expected


# Programs in languages that load the index ``i`` before the call that changes it.
TARGET_FIRST = {
    "slang": (
        PROGRAM % "v = (b[i].yx = pick(i)); o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;"
    ),
    "comp": (
        """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
ivec2 pick(inout int j) { j = 1; return ivec2(5, 6); }
void main() {
    int i = 0;
    ivec2 b[2]; b[0] = ivec2(1); b[1] = ivec2(2);
    ivec2 v = (b[i].yx = pick(i));
    o[0] = b[0].y; o[1] = b[1].y; o[2] = v.x;
}
"""
    ),
    # An assignment has no value in WGSL, but the update of a loop is written as an expression.
    "wgsl": (
        """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
fn pick(j: ptr<function, i32>) -> vec2<i32> { *j = 1; return vec2<i32>(5, 6); }
@compute @workgroup_size(1)
fn main() {
    var i: i32 = 0;
    var b: array<vec2<i32>, 2>;
    b[0] = vec2<i32>(1); b[1] = vec2<i32>(2);
    for (; i < 1; b[i].yx = pick(&i)) {}
    o[0] = f32(b[0].y); o[1] = f32(b[1].y); o[2] = f32(b[0].y);
}
"""
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("extension", TARGET_FIRST)
def test_index_is_fixed_before_the_value(tmp_path, extension, backend):
    path = tmp_path / f"program.{extension}"
    path.write_text(TARGET_FIRST[extension].lstrip(), encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    buffer = "data.o" if extension == "comp" else "o"
    result = run_on_host(tmp_path, HEADERS + code, {buffer: [0.0] * 3})
    assert result[buffer] == [5, 2, 5]


# ``overwrite`` changes both the index and the element that the compound assignment reads.
COMPOUND = {
    "hlsl": (
        """
RWStructuredBuffer<float> o : register(u0);
VEC2 overwrite(inout int j, inout VEC2 a[2]) { j = 1; a[0] = VEC2(9, 10); return VEC2(5, 6); }
[numthreads(1, 1, 1)]
void compute_main() {
    int i = 0;
    VEC2 b[2]; b[0] = VEC2(1, 1); b[1] = VEC2(2, 2);
    USE
    o[0] = b[0].x; o[1] = b[0].y; o[2] = b[1].x; o[3] = b[1].y;
}
"""
    ),
    "comp": (
        """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
VEC2 overwrite(inout int j, inout VEC2 a[2]) { j = 1; a[0] = VEC2(9, 10); return VEC2(5, 6); }
void main() {
    int i = 0;
    VEC2 b[2]; b[0] = VEC2(1, 1); b[1] = VEC2(2, 2);
    USE
    o[0] = b[0].x; o[1] = b[0].y; o[2] = b[1].x; o[3] = b[1].y;
}
"""
    ),
    "wgsl": (
        """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
fn overwrite(j: ptr<function, i32>, a: ptr<function, array<VEC2, 2>>) -> VEC2 {
    *j = 1; (*a)[0] = VEC2(9, 10); return VEC2(5, 6);
}
@compute @workgroup_size(1)
fn main() {
    var i: i32 = 0;
    var b: array<VEC2, 2>;
    b[0] = VEC2(1, 1); b[1] = VEC2(2, 2);
    USE
    o[0] = f32(b[0].x); o[1] = f32(b[0].y); o[2] = f32(b[1].x); o[3] = f32(b[1].y);
}
"""
    ),
}
COMPOUND["slang"] = COMPOUND["hlsl"]
VECTORS = {
    "float": {
        "hlsl": "float2",
        "slang": "float2",
        "comp": "vec2",
        "wgsl": "vec2<f32>",
    },
    "int": {"hlsl": "int2", "slang": "int2", "comp": "ivec2", "wgsl": "vec2<i32>"},
}
USES = {
    "update": "for (; i < 1; TARGET += overwrite(i, b)LANE) {}",
    "value": "SCALAR v = (TARGET += overwrite(i, b)LANE);",
    "statement": "TARGET += overwrite(i, b)LANE;",
}
# What the compiler of each language stores in ``b`` for each target.
COMPOUND_RESULTS = {
    # The index and the old value come after the call.
    "hlsl": {
        "b[i].yx": [9, 10, 8, 7],
        "b[i].xy": [9, 10, 7, 8],
        "b[i]": [9, 10, 7, 8],
        "b[i].x": [9, 10, 7, 2],
    },
    # The index comes before the call and the old value after it.
    "comp": {
        "b[i].yx": [15, 15, 2, 2],
        "b[i].xy": [14, 16, 2, 2],
        "b[i]": [14, 16, 2, 2],
        "b[i].x": [14, 10, 2, 2],
    },
    # The index comes before the call, and so do the old components of a swizzle.
    "slang": {
        "b[i].yx": [7, 6, 2, 2],
        "b[i].xy": [6, 7, 2, 2],
        "b[i]": [14, 16, 2, 2],
        "b[i].x": [14, 10, 2, 2],
    },
    # Both come before the call.
    "wgsl": {
        "b[i].yx": [7, 6, 2, 2],
        "b[i].xy": [6, 7, 2, 2],
        "b[i]": [6, 7, 2, 2],
        "b[i].x": [6, 10, 2, 2],
    },
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("scalar", VECTORS)
@pytest.mark.parametrize("target", COMPOUND_RESULTS["hlsl"])
@pytest.mark.parametrize("extension", COMPOUND_RESULTS)
def test_compound_assignment_reads_in_source_order(
    tmp_path, extension, target, scalar, use, backend
):
    if extension == "wgsl" and use == "value":
        pytest.skip("an assignment has no value in WGSL")
    statement = USES[use]
    if extension == "wgsl":
        statement = statement.replace("(i, b)", "(&i, &b)")
    lane = target == "b[i].x"
    source = (
        COMPOUND[extension]
        .replace("USE", statement)
        .replace("TARGET", target)
        .replace("LANE", ".x" if lane else "")
        .replace("SCALAR", scalar if lane else "VEC2")
        .replace("VEC2", VECTORS[scalar][extension])
    )
    path = tmp_path / f"program.{extension}"
    path.write_text(source.lstrip(), encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    buffer = "data.o" if extension == "comp" else "o"
    result = run_on_host(tmp_path, HEADERS + code, {buffer: [0.0] * 4})
    assert result[buffer] == COMPOUND_RESULTS[extension][target]


# The statements change ``c[0]`` and ``c[1]``, which start as 1 and 2, and leave ``i`` as 2.
TARGETS = {
    "vector_sum": ("c[i++] += uint2(1, 2); c[i++] *= 3;", [2, 3, 6, 6]),
    "vector_shift": ("c[i++] <<= 1; c[i++] |= uint2(4, 8);", [2, 2, 6, 10]),
    "swizzle": ("c[i++].yx = uint2(5, 6); c[i++].yx += uint2(1, 2);", [6, 5, 4, 3]),
    "member": (
        "Pair pairs[2]; pairs[0].v = c[0]; pairs[1].v = c[1]; pairs[i++].v += 1; pairs[i++].v.yx = 7;"
        "c[0] = pairs[0].v; c[1] = pairs[1].v;",
        [2, 2, 7, 7],
    ),
    "nested_index": (
        "int n[2]; n[0] = 1; n[1] = 0; c[n[i++]] += 4; c[n[i++]] -= 1;",
        [0, 0, 6, 6],
    ),
    "call_index": ("c[next(i)] += 4; c[next(i)] -= uint2(1, 2);", [5, 5, 1, 0]),
    "remainder": (
        "float2 h[2]; h[0] = 7.5; h[1] = 5; h[i++] %= 2.0; h[i++].x %= 3.0;"
        "c[0] = uint2(h[0] * 2); c[1] = uint2(h[1]);",
        [3, 3, 2, 5],
    ),
    "loop_update": ("for (; i < 2; c[i++] += 1) { c[1].x += 1; }", [2, 2, 5, 3]),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", TARGETS)
def test_target_is_evaluated_once(tmp_path, name, backend):
    statements, expected = TARGETS[name]
    body = (
        f"uint2 c[2]; c[0] = 1; c[1] = 2; {statements}"
        "o[0] = c[0].x; o[1] = c[0].y; o[2] = c[1].x; o[3] = c[1].y; o[4] = i;"
    )
    declarations = """
struct Pair { uint2 v; };
int next(inout int n) { n += 1; return n - 1; }
"""
    path = tmp_path / "program.hlsl"
    path.write_text(declarations + PROGRAM % body, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"o": [0.0] * 5})
    assert result["o"] == [*expected, 2]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_precise_product_evaluates_its_target_once(tmp_path, backend):
    path = tmp_path / "program.hlsl"
    statements = "precise float z = 2; float s[2]; s[0] = s[1] = 3; s[i++] *= z; o[0] = s[0]; o[1] = s[1]; o[2] = i;"
    path.write_text(PROGRAM % statements, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    product = "float __fmul_rn(float a, float b) { return a * b; }\n"
    result = run_on_host(tmp_path, HEADERS + product + code, {"o": [0.0] * 3})
    assert result["o"] == [6, 3, 1]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_pointer_in_a_target_is_evaluated_once(tmp_path, backend):
    path = tmp_path / "program.cl"
    path.write_text(
        "kernel void k(__global float4* p) { __private float4 l[3]; __private float4* w = l; int i = 0;"
        " l[0] = l[1] = l[2] = (float4)(1); (w + 1)[i++] += (float4)(2); (++w)[i++] *= 2.0f; p[0] = l[1]; }"
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    kernel = " ".join(code[code.index("k(") :].split())
    assert kernel.count("i++") == 2 and kernel.count("++w") == 1
    assert "const auto cgl_pointer_0 = (w + 1); const auto cgl_index_0 = i++;" in kernel


ORDER = """
int g = 0;
ivec2 pick(inout int j) { j = 1; return ivec2(5, 6); }
float one(inout int j) { j = 1; return 5.0; }
ivec2 pick_global() { g = 1; return ivec2(5, 6); }
"""
GLSL_ORDER = (
    """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
"""
    + ORDER
    + """
void main() {
    int i = 0;
    ivec2 b[2]; b[0] = ivec2(1); b[1] = ivec2(2);
    vec2 f[2]; f[0] = vec2(1.0); f[1] = vec2(2.0);
    %s
    o[0] = b[0].x; o[1] = b[1].x; o[2] = f[0].x; o[3] = f[1].x;
}
"""
)
HLSL_ORDER = (
    "RWStructuredBuffer<float> o : register(u0);"
    + ORDER.replace("ivec2", "int2").replace("int g", "static int g")
    + """
[numthreads(1, 1, 1)]
void compute_main() {
    int i = 0;
    int2 b[2]; b[0] = 1; b[1] = 2;
    float2 f[2]; f[0] = 1; f[1] = 2;
    %s
    o[0] = b[0].x; o[1] = b[1].x; o[2] = f[0].x; o[3] = f[1].x;
}
"""
)
# The value changes the index of the target: glslang uses the old index, DXC the new one.
MOVED_TARGETS = {
    "swizzle": ("b[i].yx = pick(i);", [6, 2, 1, 2], [1, 6, 1, 2]),
    "swizzle_global": ("b[g].yx = pick_global();", [6, 2, 1, 2], [1, 6, 1, 2]),
    "vector_operation": ("f[i] += one(i);", [1, 2, 6, 2], [1, 2, 1, 7]),
    "assignment_in_value": (
        "f[i] *= float(i = 1) * 3.0;",
        [1, 2, 3, 2],
        [1, 2, 1, 6],
    ),
    # C++17 has the order of DXC here, so only the GLSL program needs steps.
    "vector": ("b[i] = pick(i);", [5, 2, 1, 2], None),
    "vector_global": ("b[g] = pick_global();", [5, 2, 1, 2], None),
    "element": ("f[i].x = one(i);", [1, 2, 5, 2], None),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", MOVED_TARGETS)
def test_value_that_moves_the_target(tmp_path, name, backend):
    statement, glsl, hlsl = MOVED_TARGETS[name]
    glsl_folder, hlsl_folder = tmp_path / "glsl", tmp_path / "hlsl"
    glsl_folder.mkdir()
    hlsl_folder.mkdir()
    path = glsl_folder / "program.comp"
    path.write_text(GLSL_ORDER % statement, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(glsl_folder, HEADERS + code, {"data.o": [0.0] * 4})
    assert result["data.o"] == glsl

    path = hlsl_folder / "program.hlsl"
    path.write_text(HLSL_ORDER % statement, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if hlsl is None:
        assert "[&]" not in code
    else:
        result = run_on_host(hlsl_folder, HEADERS + code, {"o": [0.0] * 4})
        assert result["o"] == hlsl


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_value_that_only_reads_the_index_needs_no_steps(tmp_path, backend):
    path = tmp_path / "program.comp"
    statements = "b[i].yx = b[i + 1]; f[i] += float(i); f[i].yx = vec2(b[i]);"
    path.write_text(GLSL_ORDER % statements, encoding="utf-8")
    assert "[&]" not in crosstl.translate(
        str(path), backend=backend, format_output=False
    )


# ``select`` and ``mix`` are pure built-in functions, unless the program defines one itself.
SHADOWED = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
int select(inout int j) { int k = j; j = j + 1; return k; }
int mix(inout int j) { j = 1; return 5; }
mat2 clamp(inout int j) { j = 1; return mat2(2, 0, 0, 2); }
void main() {
    int i = 0;
    vec2 b[2]; b[0] = vec2(1, 2); b[1] = vec2(11, 12);
    int n[2]; n[0] = 1; n[1] = 11;
    mat2 m[2]; m[0] = mat2(1, 2, 3, 4); m[1] = mat2(5, 6, 7, 8);
    %s
    o[2] = i;
}
"""
VECTORS_OF_B = " o[0] = b[0].x; o[1] = b[0].y;"
SHADOWED_CASES = {
    "target": ("b[select(i)] += vec2(5, 6);" + VECTORS_OF_B, [6, 8, 1]),
    "swizzle": ("b[select(i)].yx += vec2(5, 6);" + VECTORS_OF_B, [7, 7, 1]),
    "value": ("b[i] += mix(i);" + VECTORS_OF_B, [6, 7, 1]),
    "part_of_value": (
        "b[i] += vec2(abs(mix(i)), 1);" + VECTORS_OF_B,
        [6, 3, 1],
    ),
    "integer": ("n[select(i)] += 5; o[0] = n[0]; o[1] = n[1];", [6, 11, 1]),
    "integer_step": ("n[select(i)]++; o[0] = n[0]; o[1] = n[1];", [2, 11, 1]),
    "matrix": (
        "m[select(i)] *= mat2(2, 0, 0, 2); o[0] = m[0][0].x; o[1] = m[1][0].x;",
        [2, 5, 1],
    ),
    "matrix_value": (
        "m[i] *= clamp(i); o[0] = m[0][0].x; o[1] = m[1][0].x;",
        [2, 5, 1],
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", SHADOWED_CASES)
def test_function_with_the_name_of_a_built_in(tmp_path, name, backend):
    statements, expected = SHADOWED_CASES[name]
    path = tmp_path / "program.comp"
    path.write_text(SHADOWED % statements, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"data.o": [0.0] * 3})
    assert result["data.o"] == expected


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_matrix_product_evaluates_its_target_once(tmp_path, backend):
    statement = "m[i++] *= mat2(2, 0, 0, 2); o[0] = m[0][0].x; o[1] = m[1][0].x;"
    path = tmp_path / "program.comp"
    path.write_text(SHADOWED % statement, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"data.o": [0.0] * 3})
    assert result["data.o"] == [2, 5, 1]
