"""A partial scalar array initializer in a CUDA or HIP record zeroes the remaining elements."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TILES = """
template<int I, int J, typename T>
struct Tile {
    static constexpr int count = I * J / 32;
    T lane[count] = {13, 17};
};
__device__ int sum(int i) {
    typedef Tile<16, 8, int> Fragment;
    using Saved = Fragment;
    Fragment a;
    a.lane[0] += i;
    Saved values[2];
    values[1].lane[1] += i;
    return a.lane[i & 3] + 2 * values[1].lane[(i + 1) & 3];
}
__global__ void read(int *out) {
    int i = int(threadIdx.x);
    out[i] = sum(i);
}
"""

AGGREGATES = """
constexpr int count = 4;
struct State {
    int a[count] = {3, 5};
    int b[count] = {};
    bool c[count] = {true, false, true};
};
__global__ void read(int *out) {
    int i = int(threadIdx.x);
    int count = 2;
    State first;
    State second = {};
    State third = {{7, 11, 13, 17}};
    State copy = third;
    int k = i & 3;
    out[i] = count + first.a[k] + second.b[k] + third.a[k] + copy.a[k] + (second.c[k] ? 19 : 0);
}
"""

CONSTRUCTOR = """
struct State {
    int a[4] = {3, 5};
    int b[4] = {};
    __device__ State(int k) : b{k, 17} {}
};
__global__ void read(int *out) {
    int i = int(threadIdx.x);
    State first(i);
    out[i] = first.a[i & 3] + first.b[i & 3];
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, expected",
    [
        (TILES, [(47 + 3 * i, 17, 0, 26)[i & 3] for i in range(64)]),
        (AGGREGATES, [38, 29, 47, 36] * 16),
        (CONSTRUCTOR, [(i + 3, 22, 0, 0)[i & 3] for i in range(64)]),
    ],
    ids=["tile", "aggregates", "constructor"],
)
def test_each_record_starts_with_its_own_values(
    tmp_path, suffix, target, source, expected
):
    (out,) = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(out) == expected + [-77] * 4


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_metal_initializes_every_element_of_the_fragment(tmp_path, suffix):
    path = tmp_path / f"fragment{suffix}"
    path.write_text(TILES)
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    for index, value in enumerate([13, 17, 0, 0]):
        assert f".lane[{index}] = {value};" in output
    assert "a = Tile_16_8_int_make();" in output


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("filled", [1, 65])
def test_large_array_defaults_keep_their_compact_form(tmp_path, suffix, filled):
    values = ", ".join(str(i + 1) for i in range(filled))
    source = (
        "struct State { int a[65] = {" + values + "}; };\n"
        "__global__ void read(int *out) { State first; out[0] = first.a[0]; out[1] = first.a[64]; }\n"
    )
    path = tmp_path / f"large{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert ".a = {" + values + "};" in code
    (out,) = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("i", [-77] * 6)],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": (1, 1, 1)},
    )
    assert list(out) == [1, 65 if filled == 65 else 0, -77, -77, -77, -77]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_overfull_array_default_is_refused(tmp_path, suffix):
    path = tmp_path / f"overfull{suffix}"
    path.write_text(
        "struct State { int a[2] = {1, 2, 3}; };\n"
        "__global__ void read(int *out) { State first; out[0] = first.a[0]; }\n"
    )
    with pytest.raises(TranslationDiagnostic, match="initializes an array member"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
