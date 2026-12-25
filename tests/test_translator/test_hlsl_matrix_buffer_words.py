"""An HLSL structured buffer whose element holds a matrix keeps its bytes on targets with other buffer rules.

HLSL packs the columns of a ``floatRxC`` tightly (the rows of a ``row_major`` one), so ``float3x3`` takes 36 bytes
where std430 takes 48. Such a buffer was refused by GLSL, SPIR-V, WGSL, CUDA, HIP, Mojo and Rust output unless its
layout happened to agree. It is a buffer of 32-bit words now. The program below reads and writes whole matrices, rows,
columns and elements; a Python model of the HLSL layout gives the expected bytes, so they do not depend on the planner
under test.
"""

from __future__ import annotations

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

PROGRAM = """
struct M { float3x3 r; float2 s; row_major float3x3 w; float4x4 m; float3 p; float2x2 a[2]; };
StructuredBuffer<M> items : register(t0);
RWStructuredBuffer<M> outp : register(u1);
RWStructuredBuffer<float3x3> plain : register(u2);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i > 0) { return; }
    M x = items[1];
    x.m[1][2] += 100.0;
    outp[i] = x;
    outp[1].r = mul(items[i].r, plain[0]);
    outp[1].s = mul(items[1].w, items[0].p).xy;
    outp[1].w = items[0].w * 2.0;
    outp[1].w[1][2] = 5.0;
    outp[1].w[0] += float3(1, 2, 3);
    outp[1].m = transpose(items[0].m);
    outp[1].m[3].xyz = items[1].p;
    outp[1].m[i + 1][i + 2] *= 3.0;
    outp[1].m._m00 = 7.0;
    outp[1].p = mul(items[1].m, float4(items[1].p, 1.0)).xyz;
    outp[1].a[i] = items[1].a[i + 1];
    outp[1].a[1][1][0] = determinant(items[0].a[1]);
    plain[1] = plain[0] * 4.0;
    plain[1][i + 2] = plain[0][1];
}
"""
# Member -> (first word, rows, columns, stored row by row).
MEMBERS = {
    "r": (0, 3, 3, False),
    "w": (11, 3, 3, True),
    "m": (20, 4, 4, False),
    "a0": (39, 2, 2, False),
    "a1": (43, 2, 2, False),
}
VECTORS = {"s": (9, 2), "p": (36, 3)}
WORDS = 47


def word(first, rows, columns, by_row, row, column):
    return first + (row * columns + column if by_row else column * rows + row)


def matrix(buffer, first, rows, columns, by_row=False):
    return [
        [buffer[word(first, rows, columns, by_row, r, c)] for c in range(columns)]
        for r in range(rows)
    ]


def member(buffer, element, name):
    first, *shape = MEMBERS[name]
    return matrix(buffer, element * WORDS + first, *shape)


def vector(buffer, element, name):
    first, size = VECTORS[name]
    return buffer[element * WORDS + first :][:size]


def store(buffer, first, rows, columns, by_row, value):
    for r in range(rows):
        for c in range(columns):
            buffer[word(first, rows, columns, by_row, r, c)] = value[r][c]


def product(a, b):
    return [
        [sum(x * y for x, y in zip(row, column)) for column in zip(*b)] for row in a
    ]


def transform(a, v):
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def expected(items, plain):
    outp, plain = [0.0] * (2 * WORDS), list(plain)
    outp[:WORDS] = items[WORDS:]
    outp[word(20, 4, 4, False, 1, 2)] += 100.0

    def put(name, value):
        first, *shape = MEMBERS[name]
        store(outp, WORDS + first, *shape, value)

    source = matrix(plain, 0, 3, 3)
    put("r", product(member(items, 0, "r"), source))
    outp[WORDS + 9 : WORDS + 11] = transform(
        member(items, 1, "w"), vector(items, 0, "p")
    )[:2]
    w = [[2 * x for x in row] for row in member(items, 0, "w")]
    w[1][2] = 5.0
    w[0] = [x + y for x, y in zip(w[0], (1, 2, 3))]
    put("w", w)
    m = [list(row) for row in zip(*member(items, 0, "m"))]
    m[3][:3] = vector(items, 1, "p")
    m[1][2] *= 3.0
    m[0][0] = 7.0
    put("m", m)
    point = [*vector(items, 1, "p"), 1.0]
    outp[WORDS + 36 : WORDS + 39] = transform(member(items, 1, "m"), point)[:3]
    put("a0", member(items, 1, "a1"))
    (a, b), (c, d) = member(items, 0, "a1")
    outp[WORDS + word(43, 2, 2, False, 1, 0)] = a * d - b * c
    result = [[4 * x for x in row] for row in source]
    result[2] = source[1]
    store(plain, 9, 3, 3, False, result)
    return outp, plain


def translate(tmp_path, target):
    path = tmp_path / "program.hlsl"
    path.write_text(PROGRAM, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    ("target", "compiler"),
    [("opengl", "glsl"), ("vulkan", "spirv"), ("wgsl", "wgsl"), ("rust", "rust")],
)
def test_matrix_buffers_keep_the_hlsl_bytes(tmp_path, target, compiler):
    code = translate(tmp_path, target)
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
    items = [float(value) for value in range(2 * WORDS)]
    plain = [value * 0.5 for value in range(18)]
    _, outp, result = run_compute(
        tmp_path, binary, [("f", items), ("f", [0.0] * 2 * WORDS), ("f", plain)]
    )
    wanted_outp, wanted_plain = expected(items, plain)
    assert outp == pytest.approx(wanted_outp, rel=1e-6, abs=1e-3)
    assert result == pytest.approx(wanted_plain)


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_and_hip_buffers_keep_the_hlsl_bytes(tmp_path, target):
    items = [float(value) for value in range(2 * WORDS)]
    plain = [value * 0.5 for value in range(18)]
    result = run_on_host(
        tmp_path,
        translate(tmp_path, target),
        {"items": items, "outp": [0.0] * 2 * WORDS, "plain": plain},
    )
    wanted_outp, wanted_plain = expected(items, plain)
    assert result["outp"] == pytest.approx(wanted_outp, rel=1e-6, abs=1e-3)
    assert result["plain"] == pytest.approx(wanted_plain)


def test_mojo_stores_words(tmp_path):
    code = translate(tmp_path, "mojo")
    # Element 1 of outp starts at word 47 and m._m00 is its word 20.
    assert "47" in code and "20" in code
    if validators.available("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log
