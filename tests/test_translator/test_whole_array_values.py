"""Arrays that a program reads from a buffer or writes to one as a single value, with elements stored differently."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]

RECORDS = """struct S {
    float a[2][3];
    row_major float2x3 n[2];
    float3x2 k[2];
    float16_t h[4];
    row_major float2x3 one;
    float16_t2 pair;
    float tail;
};
RWStructuredBuffer<S> s : register(u0);
RWStructuredBuffer<float> o : register(u1);
float pick(float2x3 m[2], uint i) { return m[i][0][1] * 100 + m[1 - i][1][2]; }
float sum(float a[2][3], uint i) { return a[i][0] + 10 * a[i][1] + 100 * a[1 - i][2]; }
[numthreads(1, 1, 1)]
void main() {
    float a[2][3] = s[0].a;
    float2x3 n[2] = s[0].n;
    float3x2 k[2] = s[0].k;
    float16_t h[4] = s[0].h;
    o[0] = sum(a, 0); o[1] = sum(s[0].a, 1);
    o[2] = pick(n, 0); o[3] = pick(s[0].n, 1);
    o[4] = k[1][2][0] * 100 + k[0][1][1];
    o[5] = h[1] * 100 + h[3];
    a[1][2] = -1; n[1][1][0] = -2; k[0][2][1] = -3; h[2] = -4;
    s[1].a = a; s[1].n = n; s[1].k = k; s[1].h = h;
    s[1].one = s[0].one; s[1].pair = s[0].pair; s[1].tail = 7;
    s[2].a = s[1].a; s[2].n = s[0].n; s[2].k = s[1].k; s[2].h = s[0].h;
    s[2].one = s[0].n[1];
}
"""
RECORD = "<6f12f12f4e6f2ef"


def _translate(tmp_path, source, target, suffix=".hlsl", **options):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, **options)


@pytest.mark.parametrize("target", TARGETS)
def test_arrays_of_a_record_are_copied_whole(tmp_path, target):
    size = struct.calcsize(RECORD)
    a = [float(k) for k in range(1, 7)]
    n = [float(k) for k in range(11, 23)]  # by rows
    k = [float(k) for k in range(31, 43)]  # by columns
    h = [0.5, 1.5, 2.5, 3.5]
    one, pair = [float(k) for k in range(51, 57)], [61.0, 62.0]
    first = struct.pack(RECORD, *a, *n, *k, *h, *one, *pair, 8.0)
    words = list(struct.unpack(f"<{size // 4}I", first)) + [0] * (size // 2)
    memory, out = kernel_values(
        tmp_path,
        RECORDS,
        target,
        [("I", words), ("f", [0.0] * 8)],
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )
    assert out[:6] == [
        1 + 20 + 600,
        4 + 50 + 300,
        12 * 100 + 22,
        18 * 100 + 16,
        # k[1][2][0] is the third row of the first column, k[0][1][1] the second row of the second one.
        39 * 100 + 35,
        1.5 * 100 + 3.5,
    ]
    stored = [
        struct.unpack(
            RECORD, struct.pack(f"<{size // 4}I", *memory[at : at + size // 4])
        )
        for at in (size // 4, size // 2)
    ]
    a[5], n2, k[5], h2 = -1.0, [*n], -3.0, [*h]
    n2[9], h2[2] = -2.0, -4.0
    assert stored[0] == (*a, *n2, *k, *h2, *one, *pair, 7.0)
    assert stored[1] == (*a, *n, *k, *h, *n[6:], 0.0, 0.0, 0.0)


CONSTANTS = """cbuffer C : register(b0) { row_major float3x3 ms[2]; row_major float2x3 ns[3]; float2x3 cs[2]; };
RWStructuredBuffer<float> o : register(u1);
float pick(float3x3 a[2], uint i) { return a[i][0][1] + a[1][i][2]; }
[numthreads(1, 1, 1)]
void main() {
    float3x3 c[2] = ms; float2x3 n[3] = ns; float2x3 d[2] = cs;
    o[0] = c[1][0][2]; o[1] = n[2][1][0]; o[2] = d[1][0][2]; o[3] = pick(ms, 1);
}
"""


def test_metal_block_parameter_avoids_array_and_scalar_locals(tmp_path):
    source = CONSTANTS.replace("float3x3 c[2]", "float c1 = 0; float3x3 c[2]")
    code = _translate(tmp_path, source, "metal", format_output=False)
    assert "constant C& c2 [[" in code
    assert "float3x3 c[2] =" in code
    for member in ("ms", "ns", "cs"):
        assert f"c2.{member}[" in code
    assert "o[0] = c[1][2][0];" in code


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "vulkan", "wgsl", "slang", "metal"]
)
def test_row_major_arrays_of_a_constant_buffer_are_read_whole(tmp_path, target):
    code = _translate(tmp_path, CONSTANTS, target)
    language = VALUE_TARGETS.get(target, target) or "spirv"
    if not validators.available(language):
        pytest.skip(f"no validator for {language}")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log
