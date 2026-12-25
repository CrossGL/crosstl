"""HLSL byte-address, append, consume and counter buffers in WGSL output, run on Vulkan.

WGSL output refused them ("WGSL target does not support RWByteAddressBuffer resources yet").
"""

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal
from tests.test_translator.test_memory_views import _results

BYTES = """RWByteAddressBuffer words : register(u0);
ByteAddressBuffer source : register(t1);
RWStructuredBuffer<uint> outp : register(u2);
uint second(RWByteAddressBuffer b, uint at) { return b.Load(at + 4); }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint old, size;
    int least;
    source.GetDimensions(size);
    words.InterlockedAdd(4, 3, old);
    words.InterlockedMin(12, -5, least);
    words.InterlockedCompareExchange(0, 1, 7, outp[4]);
    words.Store3(16, source.Load3(id.x * 4));
    words.Store(28, asuint(asfloat(source.Load(0)) * 2.0));
    outp[0] = old;
    outp[1] = size;
    outp[2] = second(words, 0);
    outp[3] = uint(least);
}
"""
QUEUES = """struct Item { float2 at; uint id; };
ConsumeStructuredBuffer<Item> input : register(u0);
AppendStructuredBuffer<Item> output : register(u1);
RWStructuredBuffer<uint> outp : register(u2);
[numthreads(1, 1, 1)]
void main() {
    Item item = input.Consume();
    item.id += 100;
    output.Append(item);
    uint first = outp.IncrementCounter();
    uint next = outp.IncrementCounter();
    uint count, stride;
    output.GetDimensions(count, stride);
    outp[0] = first;
    outp[1] = next;
    outp[2] = outp.DecrementCounter();
    outp[3] = count * 1000 + stride;
}
"""


def test_byte_address_buffers_are_words(tmp_path):
    one = 0x3F800000
    buffers = [[1, 10, 0, 7, 0, 0, 0, 0], [one, 5, 6], [0] * 5]
    words, _source, outp = _results(tmp_path, "wgsl", BYTES, ".hlsl", buffers)
    assert words == [7, 13, 0, 2**32 - 5, one, 5, 6, 0x40000000]
    assert outp == [10, 12, 13, 7, 1]


def test_queues_and_counters_are_buffers_of_their_own(tmp_path):
    items = [11, 12, 1, 21, 22, 2, 31, 32, 3]
    # The counters follow the declared bindings: two items to consume, five appended ones and nothing counted.
    buffers = [items, [0] * 24, [0] * 4, [2], [5], [0]]
    _input, output, outp, *counters = _results(
        tmp_path, "wgsl", QUEUES, ".hlsl", buffers
    )
    assert output[15:18] == [21, 22, 102] and sum(output) == 145
    assert outp == [0, 1, 1, 8012]
    assert counters == [[1], [6], [1]]


def test_a_rasterizer_ordered_buffer_is_refused(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        "RasterizerOrderedByteAddressBuffer b : register(u0);\n"
        "float4 main(float4 p : SV_Position) : SV_Target { b.Store(0, 1u); return p; }\n"
    )
    with pytest.raises(WGSLRefusal, match="order"):
        crosstl.translate(str(path), backend="wgsl")
