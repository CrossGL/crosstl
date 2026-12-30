"""An element of a buffer stored as 32-bit words can be an ``out`` or ``inout`` argument.

The elements of ``P`` below lie elsewhere under std430, C++, Mojo and glam rules, so every target stores the buffer as
words, and ``bump(b[i].a)`` had no l-value to pass and was refused. The copies that ``out`` and ``inout`` parameters
make are statements now. A Python model of the program gives the expected bytes.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

HEADER = """
struct P { float a; float3 b; float3x3 m; int k; float4 t; };
RWStructuredBuffer<P> b : register(u0);
RWStructuredBuffer<P> c : register(u1);
RWStructuredBuffer<float> r : register(u2);
void bump(inout float x) { x += 1.0; }
uint next(inout uint calls) { calls += 1; return calls; }
void update(inout P p, float k) { p.b *= k; p.a += p.b.y; p.m[1] = p.b; p.t.w = k; }
float take(inout float3 v, float s, out int n) { v = v.yzx + s; n = (int)v.x; return dot(v, v); }
void trade(inout float p, inout float q) { float t = p; p = q; q = t; }
"""
MAIN = """
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int i = id.x;
    if (i > 0) { return; }
    uint calls = 0;
    %s
}
"""
PROGRAM = HEADER + MAIN % """
    bump(b[i].a);
    bump(b[next(calls)].b.y);
    update(b[i + 1], 2.0);
    float s = take(b[i].b, 1.0, c[i].k);
    r[0] = s + 2.0 * take(c[next(calls) - 1].b, s, i);
    r[1] = i;
    trade(b[0].a, b[1].a);
    if (take(b[0].b, 0.5, c[1].k) > 3.0) bump(c[0].t.z); else update(c[1], 3.0);
    for (uint j = 0; j < 2; j++) bump(b[j].m[j][1]);
    s += take(b[1].b, 2.0, b[0].k);
    r[2] = s;
    r[3] = calls;
    r[4] = b[0].k; r[5] = c[0].k; r[6] = c[1].k;
"""
WORDS = 18  # a: 0, b: 1-3, m: 4-12 by columns, k: 13, t: 14-17


def expected(b, c):
    """The float words of both buffers and ``r`` after the program, with zero for the integer words."""
    b, c, r = list(b), list(c), []

    def take(buffer, first, s):
        x, y, z = buffer[first : first + 3]
        value = buffer[first : first + 3] = [y + s, z + s, x + s]
        return sum(item * item for item in value), int(value[0])

    def update(buffer, start, k):
        vector = [item * k for item in buffer[start + 1 : start + 4]]
        buffer[start + 1 : start + 4] = vector
        buffer[start] += vector[1]
        for column in range(3):
            buffer[start + 4 + 3 * column + 1] = vector[column]
        buffer[start + 17] = k

    b[0] += 1
    b[WORDS + 2] += 1
    update(b, WORDS, 2.0)
    s, first = take(b, 1, 1.0)
    length, i = take(c, WORDS + 1, s)
    r += [s + 2 * length, i]
    b[0], b[WORDS] = b[WORDS], b[0]
    length, second = take(b, 1, 0.5)
    assert length > 3
    c[16] += 1
    for j in range(2):
        b[j * WORDS + 4 + 3 + j] += 1
    length, third = take(b, WORDS + 1, 2.0)
    r += [s + length, 2, third, first, second]
    return b, c, r


def translate(tmp_path, target, source=PROGRAM, suffix="hlsl"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def filled(start):
    values = [float(start + value) for value in range(2 * WORDS)]
    values[13] = values[WORDS + 13] = 0.0
    return values


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "rust", "cuda", "hip"])
def test_elements_are_copied_in_and_out(tmp_path, target):
    code = translate(tmp_path, target)
    b, c, r = filled(1), filled(5), [0.0] * 7
    if target in ("cuda", "hip"):
        result = list(run_on_host(tmp_path, code, {"b": b, "c": c, "r": r}).values())
    else:
        compiler = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
        if not (
            validators.available(compiler)
            and validators.command("spirv-as")
            and validators.command("spirv-dis")
        ):
            pytest.skip(f"no compiler for {compiler} is installed")
        assembly = execution.as_spirv(compiler, code)
        assert assembly, code
        (tmp_path / "program.spvasm").write_text(assembly, encoding="utf-8")
        binary = tmp_path / "program.spv"
        run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
        result = run_compute(tmp_path, binary, [("f", b), ("f", c), ("f", r)])
    for values, wanted in zip(result, expected(b, c)):
        # The integer words are denormal numbers when they are read as floats.
        assert values == pytest.approx(wanted, rel=1e-6, abs=1e-30)


def test_mojo_copies_elements(tmp_path):
    code = translate(tmp_path, "mojo")
    assert re.search(r"\bbump\(cgl_element_argument0\)", code), code
    if validators.available("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log


def test_an_index_that_nothing_changes_stays_in_place(tmp_path):
    code = translate(tmp_path, "opengl", HEADER + MAIN % "bump(b[i + 1].a);")
    assert "cgl_element_place" not in code, code
    assert code.count("i + 1") == 2, code


@pytest.mark.parametrize(
    ("body", "place"),
    [
        ("i = 1; float x = take(b[i].b, 1.0, i);", True),
        ("float x = take(b[next(calls)].b, 1.0, i);", True),
        ("int n; float x = take(b[i].b, 1.0, n);", False),
    ],
)
def test_an_index_is_evaluated_before_the_call(tmp_path, body, place):
    code = translate(tmp_path, "opengl", HEADER + MAIN % body)
    assert bool(re.search(r"\bcgl_element_place|\bindex_0 = ", code)) == place, code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl"])
def test_an_earlier_argument_has_its_value_before_the_step(tmp_path, target):
    source = HEADER + "void mix2(uint n, uint m, inout float x) { x += n + 10 * m; }"
    body = "calls = 3; mix2(calls, next(calls), b[0].a); r[0] = calls;"
    before = filled(1)
    buffers = [("f", before), ("f", filled(5)), ("f", [0.0] * 2)]
    values = kernel_values(
        tmp_path, source + MAIN % body, target, buffers, 1, suffix=".hlsl"
    )
    assert values == [[before[0] + 43.0, *before[1:]], filled(5), [4.0, 0.0]]


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    ("body", "vector", "results"),
    [
        (
            "while (take(b[0].b, 1.0, n) < 100.0) { r[0] += 1.0; }",
            [5.0, 6.0, 7.0],
            [2.0, 0.0],
        ),
        (
            "do { r[0] += 1.0; if (i < 1) continue; r[1] = 9.0; } while (take(b[0].b, 1.0, n) < 100.0);",
            [5.0, 6.0, 7.0],
            [3.0, 0.0],
        ),
        (
            "bool x = i > 0 && take(b[0].b, 1.0, n) > 3.0; bool y = i < 1 && take(b[0].b, 1.0, n) > 3.0; "
            "r[0] = x; r[1] = y;",
            [4.0, 5.0, 3.0],
            [0.0, 1.0],
        ),
        (
            "r[0] = i < 1 ? take(b[0].b, 1.0, n) : 0.0; r[1] = i > 0 ? take(b[0].b, 1.0, n) : 7.0;",
            [4.0, 5.0, 3.0],
            [50.0, 7.0],
        ),
        (
            "r[0] = b[0].b.x + take(b[0].b, 1.0, n); r[1] = n;",
            [4.0, 5.0, 3.0],
            [52.0, 4.0],
        ),
    ],
)
def test_a_call_inside_an_expression_runs_in_its_place(
    tmp_path, target, body, vector, results
):
    before = filled(1)
    buffers = [("f", before), ("f", filled(5)), ("f", [0.0] * 2)]
    values = kernel_values(
        tmp_path, HEADER + MAIN % f"int n; {body}", target, buffers, 1, suffix=".hlsl"
    )
    assert values == [[before[0], *vector, *before[4:]], filled(5), results]


def test_outputs_of_built_in_functions_are_copied(tmp_path):
    body = "r[0] = 1.0 + modf(b[0].a, b[1].a); float x; frexp(r[0], b[0].b.y);"
    for target in ("opengl", "wgsl", "vulkan"):
        compiler = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
        code = translate(tmp_path, target, HEADER + MAIN % body)
        if validators.available(compiler):
            verdict = validators.validate(compiler, code, "compute")
            assert verdict.accepted, verdict.log
