"""The 64-bit atomics of HLSL's byte-address buffers in outputs that have no such buffer method."""

from __future__ import annotations

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """RWByteAddressBuffer Vis : register(u0);
RWStructuredBuffer<uint> Seen : register(u1);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint64_t old;
    uint64_t value = (uint64_t(id.x) << 32) | 7;
    Vis.InterlockedMax64(8, value, old);
    Vis.InterlockedAdd64(24, value);
    int64_t least;
    Vis.InterlockedMin64(32, -int64_t(id.x), least);
    Vis.InterlockedCompareExchange64(40, 0, 9, old);
    Seen[id.x] = Vis.Load(id.x * 4 + 48);
    Vis.InterlockedOr(0, 1u << id.x);
}
"""
WORDS = [0, 1, 2, 3, 4, 5, 6, 7, 5, 0, 0, 0, 20, 21, 22, 23]


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["vulkan", "opengl", "slang"])
def test_the_operations_change_the_64_bit_words(tmp_path, target):
    words, seen = _results(tmp_path, target, SOURCE, ".hlsl", [WORDS, [0] * 4])

    assert words[:2] == [15, 1]
    assert words[2:4] == [7, 3]
    assert words[6:8] == [34, 13]
    assert words[8:10] == [0xFFFFFFFD, 0xFFFFFFFF]
    assert words[10:12] == [9, 0]
    assert seen == [20, 21, 22, 23]


@pytest.mark.parametrize("target", ["vulkan", "opengl"])
def test_buffers_without_a_register_share_the_binding_they_get(tmp_path, target):
    source = SOURCE.replace(" : register(u0)", "").replace(" : register(u1)", "")
    words, _seen = _results(tmp_path, target, source, ".hlsl", [WORDS, [0] * 4])

    assert words[:4] == [15, 1, 7, 3]


def test_both_views_have_the_binding_of_the_buffer(tmp_path):
    glsl = _translate(tmp_path, SOURCE, "opengl")

    assert glsl.count("binding = 0)") == 3
    assert "atomicMax(Vis_uint64_t[" in glsl
    assert "atomicMin(Vis_int64_t[" in glsl


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_and_hip_take_a_pointer_of_the_width(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)

    assert "((uint64_t*)(Vis))[" in code
    assert "atomicOr(&((" in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_signed_32_bit_minimum_takes_a_signed_pointer(tmp_path, target):
    source = SOURCE.replace(
        "Vis.InterlockedOr(0, 1u << id.x);", "Vis.InterlockedMin(0, -int(id.x));"
    )

    assert "atomicMin(&((int*)(Vis))[" in _translate(tmp_path, source, target)
