"""Buffer elements and constant references over Direct3D's limits: 2,048 bytes for an element, 65,536 for a cbuffer."""

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values

FRAME = """#include <metal_stdlib>
using namespace metal;
struct Item {{ float4x4 transform; float3 color; uint id; }};
struct Frame {{ float4x4 view; Item items[{count}]; float3 light; uint last; }};
kernel void read({space} Frame& frame [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {{
    Item item = frame.items[i + 1];
    out[i] = frame.items[i].transform[2] + float4(item.color + frame.light, float(frame.items[frame.last].id));
}}
"""
# Words of Item and of Frame in MSL: float4x4 (16), float3 and a uint on its own 16 bytes (4 + 4).
ITEM, VIEW = 24, 16

UPDATE = """#include <metal_stdlib>
using namespace metal;
struct Item { float2 a; atomic_uint hits; uint pad; };
struct Table { Item items[160]; float4 total; };
kernel void update(device Table* tables [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    tables[1].items[i].a.y += 3.0;
    atomic_fetch_add_explicit(&tables[1].items[7].hits, i + 1, memory_order_relaxed);
    tables[0].total[i] = tables[1].items[i].a.x;
}
"""


def _frame(count):
    """The words of a Frame of ``count`` items, and the values that ``read`` gives for them."""
    words = [float(index % 997) for index in range(VIEW + count * ITEM + 8)]
    light = VIEW + count * ITEM
    data = [struct.unpack("<I", struct.pack("<f", word))[0] for word in words]
    data[light + 4] = 2  # Frame.last
    data[VIEW + 2 * ITEM + 20] = 41  # Item.id of items[2]
    expected = []
    for lane in range(4):
        row = VIEW + lane * ITEM + 8
        color = VIEW + (lane + 1) * ITEM + 16
        expected += [
            words[row + k] + words[color + k] + words[light + k] for k in range(3)
        ]
        expected.append(words[row + 3] + 41)
    return data, expected


@pytest.mark.parametrize("space", ["constant", "device const"])
@pytest.mark.parametrize("count", [40, 900])
@pytest.mark.parametrize("target", ["directx", "vulkan"])
def test_large_structures_are_read_at_the_offsets_of_the_source(
    tmp_path, target, count, space
):
    data, expected = _frame(count)
    source = FRAME.format(count=count, space=space)
    values = kernel_values(
        tmp_path, source, target, [("I", data), ("f", [0.0] * 16)], 4
    )
    assert values[1] == expected


@pytest.mark.parametrize("target", ["directx", "vulkan"])
def test_large_elements_are_updated_member_by_member(tmp_path, target):
    table = 160 * 4 + 4
    data = [0] * (2 * table)
    for lane in range(4):
        data[table + 4 * lane : table + 4 * lane + 2] = struct.unpack(
            "<2I", struct.pack("<2f", lane + 0.5, lane)
        )
    (values,) = kernel_values(tmp_path, UPDATE, target, [("I", data)], 4)
    floats = struct.unpack(f"<{len(values)}f", struct.pack(f"<{len(values)}I", *values))
    assert floats[160 * 4 : table] == (0.5, 1.5, 2.5, 3.5)
    assert [floats[table + 4 * lane + 1] for lane in range(4)] == [3.0, 4.0, 5.0, 6.0]
    assert values[table + 4 * 7 + 2] == 1 + 2 + 3 + 4


@pytest.mark.parametrize(
    "count, declaration",
    [
        (600, "cbuffer frame_block : register(b0)"),
        (900, "StructuredBuffer<uint> frame : register(t0);"),
    ],
)
def test_only_references_over_the_limit_leave_the_constant_buffers(
    tmp_path, count, declaration
):
    path = tmp_path / "frame.metal"
    path.write_text(FRAME.format(count=count, space="constant"))
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    assert declaration in hlsl
    if shutil.which("dxc"):
        (tmp_path / "out.hlsl").write_text(hlsl)
        command = ["dxc", "-T", "cs_6_2", "-E", "CSMain", "out.hlsl"]
        ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr


def test_large_elements_of_an_append_buffer_are_refused(tmp_path):
    path = tmp_path / "append.hlsl"
    path.write_text(
        "struct S { float4 v[200]; };\nAppendStructuredBuffer<S> all;\nStructuredBuffer<float4> one;\n"
        "[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {\n"
        "    S s; for (int k = 0; k < 200; k++) s.v[k] = one[k];\n    all.Append(s);\n}\n"
    )
    with pytest.raises(StructuredLayoutUnsupportedError, match="2048 bytes, not 3200"):
        crosstl.translate(str(path), backend="directx", format_output=False)
