"""A constant table that a pointer of another element type reads keeps its bytes when it is declared as words."""

from __future__ import annotations

import struct

import pytest

from crosstl.translator.codegen.directx_values import (
    DirectXSpecializationConstantError,
)
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.semantics.wide_integers import WideIntegerUnsupportedError
from tests.test_translator.test_memory_views import TARGETS, _results, _translate

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
TABLES = HEADER + """struct Record { float a; short b[2]; uchar c[4]; };
constant ulong grid[3] = {0x0102030405060708, 0xf1f2f3f4f5f6f7f8, 5};
constant float2 pairs[2] = {float2(1.0f, -2.0f), float2(3.0f)};
constant uchar bytes[6] = {1, 2, 3, 4, 250, uchar(1 << 3 | 1)};
constant short shorts[3] = {-1, 2};
constant Record records[2] = {{1.5f, {-1, 2}, {1, 2, 3, 4}}, {2.5f, {3}, {7}}};
kernel void run(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    for (uint k = i; k < 24; ++k) out[k] = ((constant uchar*)grid)[k];
    for (uint k = i; k < 4; ++k) out[24 + k] = ((constant uint*)pairs)[k];
    for (uint k = i; k < 6; ++k) out[28 + k] = ((constant uint*)records)[k];
    out[34] = *(constant uint*)(bytes + i);
    out[35] = *(constant uint*)(shorts + i);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_table_keeps_its_bytes(tmp_path, target):
    (out,) = _results(tmp_path, target, TABLES, ".metal", [[0] * 36])
    records = struct.pack("<fhh4BfhhI", 1.5, -1, 2, 1, 2, 3, 4, 2.5, 3, 0, 7)
    assert out == [
        *struct.pack("<3Q", 0x0102030405060708, 0xF1F2F3F4F5F6F7F8, 5),
        *struct.unpack("<4I", struct.pack("<4f", 1.0, -2.0, 3.0, 3.0)),
        *struct.unpack("<6I", records),
        0x04030201,
        0x0002FFFF,
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_a_value_that_is_not_known_is_refused(tmp_path, target):
    source = HEADER + """constant ulong seed [[function_constant(0)]];
constant ulong grid[2] = {seed, 5};
kernel void run(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = ((constant uchar*)grid)[i];
}
"""
    # HLSL output has no 64-bit specialization constants, and WGSL no 64-bit integers.
    refusals = (
        PointerReinterpretationError,
        SpirvLoweringRefused,
        DirectXSpecializationConstantError,
        WideIntegerUnsupportedError,
    )
    with pytest.raises(refusals):
        _translate(tmp_path, source, target)
