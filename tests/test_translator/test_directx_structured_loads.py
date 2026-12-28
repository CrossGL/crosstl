"""Structured-buffer reads used immediately by an HLSL instruction must be values."""

import pytest

import crosstl
from crosstl.translator.refusals import DirectXRefusal
from tests.kernel_value_helpers import run_code
from tests.test_translator.test_directx_float_atomics import _compile
from tools.coverage.validators import host_workgroup_defines

INPUT = [-13, -1, 0, 1, 5, 78]
SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void probe(QUALIFIER device int* src [[buffer(0)]],
                  device int* dst [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]]) {
    uint i = id.x;
    BODY
}
"""


@pytest.mark.parametrize(
    "qualifier, body, expected",
    [
        ("", "dst[i] = -src[i];", [-x for x in INPUT]),
        ("const", "dst[i] = max(src[i], 2);", [max(x, 2) for x in INPUT]),
        (
            "const",
            """switch (src[i]) {
                case 0: dst[i] = 1; break;
                case 1: dst[i] = 3; break;
                default: dst[i] = 2; break;
            }""",
            [2, 2, 1, 3, 2, 2],
        ),
        (
            "",
            """threadgroup atomic_int cell;
            atomic_store_explicit(&cell, src[i], memory_order_relaxed);
            int old = atomic_fetch_add_explicit(&cell, 5, memory_order_relaxed);
            dst[i] = old * 100 + atomic_load_explicit(&cell, memory_order_relaxed);""",
            [101 * x + 5 for x in INPUT],
        ),
    ],
    ids=["negate", "max", "switch", "atomic"],
)
def test_structured_load_operand(tmp_path, qualifier, body, expected):
    path = tmp_path / "read.metal"
    path.write_text(SOURCE.replace("QUALIFIER", qualifier).replace("BODY", body))
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "src[i]" in code
    _compile(code, tmp_path, flags=host_workgroup_defines(code))
    result = run_code(
        tmp_path,
        "hlsl",
        code,
        [("i", INPUT), ("i", [0] * len(INPUT))],
        len(INPUT),
        dx_layout=True,
    )
    assert result[1] == expected


def test_index_evaluated_once_with_the_same_overload(tmp_path):
    path = tmp_path / "typed.hlsl"
    path.write_text("""
StructuredBuffer<int> entries : register(t0);
RWStructuredBuffer<int> sink : register(u1);
int pick(int x) { return 7 + x; }
int pick(float x) { return 9999; }
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    int value = pick(entries.Load(i++));
    sink[id.x] = value * 100 + int(i);
}
""")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert code.count("i++") == 1
    _compile(code, tmp_path)
    result = run_code(
        tmp_path,
        "hlsl",
        code,
        [("i", INPUT), ("i", [0] * len(INPUT))],
        len(INPUT),
        dx_layout=True,
    )
    assert result[1] == [(7 + x) * 100 + i + 1 for i, x in enumerate(INPUT)]


def test_only_structured_elements_change_to_subscripts(tmp_path):
    path = tmp_path / "mixed.hlsl"
    path.write_text("""
StructuredBuffer<int> entries : register(t0);
RWStructuredBuffer<int> sink : register(u1);
ByteAddressBuffer words : register(t2);
Buffer<int> texels : register(t3);
Texture2D<int> pixels : register(t4);
[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    int value = entries.Load(i);
    int rawValue = int(words.Load(i * 4u));
    int typedValue = texels.Load(i);
    int pixelValue = pixels.Load(int3(id.xy, 0));
    uint status;
    int checked = texels.Load(i, status);
    sink[i] = value + rawValue + typedValue + pixelValue
            + (CheckAccessFullyMapped(status) ? checked : 0);
}
""")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "int value = entries[i];" in code
    assert "words.Load((i * 4u))" in code
    assert "texels.Load(i).x" in code
    assert "pixels.Load(int3(id.xy, 0)).x" in code
    assert "texels.Load(i, crosstl_residency_status_" in code
    _compile(code, tmp_path)


def test_buffer_load_never_drops_a_status_operand(tmp_path):
    path = tmp_path / "status.cgl"
    path.write_text("""
shader main {
    StructuredBuffer<int> input;
    RWStructuredBuffer<int> outp;
    compute {
        void main() {
            uint status;
            int value = buffer_load(input, 0, status);
            outp[0] = value + int(status);
        }
    }
}
""")
    with pytest.raises(DirectXRefusal, match="buffer_load.*requires 2.*got 3"):
        crosstl.translate(str(path), backend="directx", format_output=False)
