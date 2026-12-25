"""Records of buffer addresses that a Metal kernel reads at a stride the host sets, as Apple's ray tracing samples do."""

import re

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Triangles { device float3* normals; constant uint* ids; };
kernel void k(device void* resources [[buffer(0)]], constant uint& stride [[buffer(1)]],
              device float3* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device Triangles& t = *(device Triangles*)((device char*)resources + stride * i);
    o[i] = t.normals[t.ids[i]];
}
"""


def _metal(tmp_path, source):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return re.sub(r"\s+", " ", crosstl.translate(str(path), backend="metal"))


def test_metal_keeps_the_view(tmp_path):
    text = _metal(tmp_path, SOURCE)
    assert re.search(r"device float3 ?\* ?normals; constant uint ?\* ?ids;", text)
    assert re.search(
        r"device Triangles ?& ?t = \*reinterpret_cast<device Triangles ?\*>\( ?"
        r"reinterpret_cast<device char ?\*>\(resources\) \+ stride \* i\);",
        text,
    )


def test_a_pointer_to_private_memory_stays_refused(tmp_path):
    source = SOURCE.replace("constant uint* ids", "thread uint* ids")
    with pytest.raises(Exception, match="cannot"):
        _metal(tmp_path, source)
