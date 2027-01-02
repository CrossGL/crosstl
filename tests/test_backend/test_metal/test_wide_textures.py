"""Textures of 64-bit integers in Metal output, compiled where Apple's compiler exists."""

import crosstl
from tests.metal_compiler import compile_where_available

SOURCE = """RWTexture2D<uint64_t> image : register(u0);
RWTexture2DArray<uint64_t> layers : register(u1);
RWTexture1D<uint64_t> row : register(u2);
RWTexture3D<uint64_t> volume : register(u3);
RWTexture2D<uint64_t> many[2] : register(u4);
RWStructuredBuffer<uint64_t> o : register(u6);
void put(RWTexture2D<uint64_t> texels, uint2 at, uint64_t value) { InterlockedMax(texels[at], value); }
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint64_t depth = 7ull << 40;
    put(image, id.xy, depth | id.x);
    put(many[1], id.xy, 9ull);
    InterlockedMin(layers[id], depth);
    InterlockedMax(row[id.x], 3ull);
    InterlockedMax(volume[id], image[id.xy]);
    image[id.xy + 1] = many[0][id.xy] + 1;
    layers[id] = 5;
    uint width, height;
    image.GetDimensions(width, height);
    o[id.x] = width + row[id.x] + volume[id] + layers[id];
}
"""


def test_every_shape_and_operation_compiles(tmp_path):
    path = tmp_path / "visibility.hlsl"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    for shape in ("1d", "2d", "2d_array", "3d"):
        assert f"texture{shape}<ulong, access::read_write>" in code
    compile_where_available(tmp_path, code)


def test_the_text_of_metal_textures_compiles_again(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void pass(texture2d<ulong, access::read_write> image [[texture(0)]],
                 texture2d<ulong, access::read> seen [[texture(1)]],
                 texture2d<ulong, access::write> made [[texture(2)]],
                 uint2 id [[thread_position_in_grid]]) {
    ulong4 texel = seen.read(id);
    image.atomic_max(id, texel);
    image.atomic_min(id, ulong4(7ul << 40, 0, 0, 0));
    image.write(texel + 1, id + 1);
    image.fence();
    made.write(image.read(id), id);
}
"""
    compile_where_available(tmp_path, source)
    path = tmp_path / "pass.metal"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "image.atomic_max(uint2(id), texel.x);" in code
    compile_where_available(tmp_path, code)
