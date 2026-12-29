"""Entries of a Metal file full of instantiations, as MLX's and llama.cpp's are, are read without the others."""

import pytest

import crosstl
from crosstl.project.pipeline import materialize_metal_source_for_target

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T> T doubled(T value) { return value + value; }
template <typename T> [[kernel]] void scale(device T* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  data[i] = doubled<T>(data[i]);
}
template [[host_name("scale_int")]] [[kernel]] void scale<int>(device int*, uint);
template [[host_name("scale_uint")]] [[kernel]] void scale<uint>(device uint*, uint);
template [[host_name("scale_float")]] [[kernel]] void scale<float>(device float*, uint);
kernel void plain(device int* data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] = doubled<int>(3); }
kernel void bare(device int* data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] += 1; }
"""
NAMES = ("scale_int", "scale_uint", "scale_float")


@pytest.mark.parametrize(
    "entries, kept",
    (
        (("scale_uint",), ("scale_uint",)),
        (("scale_float", "scale_int"), ("scale_int", "scale_float")),
        (("plain", "scale_uint"), ("scale_uint",)),
        (("plain",), ()),
        (("bare", "plain"), ()),
        (("absent",), NAMES),
        (("absent", "scale_uint"), NAMES),
        ((), NAMES),
    ),
)
def test_only_the_instantiations_of_the_entries_are_read(tmp_path, entries, kept):
    text = materialize_metal_source_for_target(
        source=SOURCE,
        file_path=tmp_path / "scale.metal",
        target="opengl",
        entry_points=entries,
    ).text
    assert tuple(name for name in NAMES if f'"{name}"' in text) == kept
    plain = {name for name in ("plain", "bare") if f"void {name}(" in text}
    assert plain == ({"plain", "bare"} if kept == NAMES else {*entries} - {*kept})


def test_only_kernels_that_nothing_names_leave_the_text(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
#define ADD(NAME, N) \\
kernel void NAME(device int* data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] += N; }
ADD(one, 1)
ADD(two, 2)
ADD(three, 3)
struct Counts { int three; };
template <typename T> T twice(T value) { return value + value; }
[[host_name("other")]] kernel void four(device Counts* data [[buffer(0)]]) { data->three = twice(4); }
[[kernel]] void five(device int* data [[buffer(0)]]) { *data = 5; }
vertex float4 corner(uint i [[vertex_id]]) { return float4(twice(float(i))); }
"""
    text = materialize_metal_source_for_target(
        source=source,
        file_path=tmp_path / "counts.metal",
        target="opengl",
        entry_points=("one",),
    ).text
    names = ("one", "two", "three", "four", "five", "corner")
    kept = [name for name in names if f" {name}(" in text]
    assert kept == ["one", "three", "corner"]


@pytest.mark.parametrize("entry", ("scale_uint", "plain", "bare"))
@pytest.mark.parametrize("target", ("opengl", "directx", "vulkan", "wgsl"))
def test_every_way_to_ask_for_an_entry_gives_the_same(tmp_path, target, entry):
    path = tmp_path / "scale.metal"
    path.write_text(SOURCE, encoding="utf-8")
    alone = crosstl.translate(str(path), target, entry_point=entry)
    for entries in ([*NAMES, "plain", "bare"], ["scale_uint", "plain", "bare"]):
        assert crosstl.translate_entries(str(path), target, entries)[entry] == alone
