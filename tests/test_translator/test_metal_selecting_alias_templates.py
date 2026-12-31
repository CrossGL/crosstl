"""Alias templates that select one of a file's own structures with ``conditional_t``."""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
namespace pieces {
template <bool wide>
struct Turned {
    static constant constexpr short count = 4;
    template <typename U> using piece_t = metal::vec<U, count>;
    template <typename C, typename A, bool turn = false>
    static void add(thread piece_t<C>& c, const thread piece_t<A>& a, metal::bool_constant<turn>) {
        c += turn ? piece_t<C>(a.wzyx) : piece_t<C>(a);
    }
    static float scale() { return wide ? 2.0f : 3.0f; }
};
struct Plain {
    static constant constexpr short count = 4;
    template <typename U> using piece_t = metal::vec<U, count>;
    static float scale() { return 5.0f; }
};
template <bool wide>
using Chosen = SELECTION;

template <typename T, short N, class Piece>
struct Tile {
    using piece_type = typename Piece::template piece_t<T>;
    piece_type values[N];
    Tile() thread {}
    thread piece_type& at(const short i) { return values[i]; }
    const thread piece_type& at(const short i) const { return values[i]; }
};
}

template <typename T, bool wide>
void run(device float* out, const device float* in, uint i) {
    using Sum = pieces::Turned<wide>;
    using Input = pieces::Chosen<wide>;
    pieces::Tile<float, 1, Sum> sum;
    pieces::Tile<T, 1, Input> input;
    sum.at(0) = float4(1.0f);
    input.at(0) = metal::vec<T, 4>(in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3]);
    Sum::add(sum.at(0), input.at(0), metal::true_type{});
    for (int j = 0; j < 4; ++j) out[4 * i + j] = sum.at(0)[j] * Input::scale();
}

kernel void choose(device float* out [[buffer(0)]], const device float* in [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    if (i == 0) run<half, true>(out, in, i);
    else run<float, false>(out, in, i);
}
"""
SELECTIONS = (
    "metal::conditional_t<wide, Turned<true>, Plain>",
    "typename metal::conditional<wide, Turned<true>, Plain>::type",
)


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "wgsl", "slang"))
@pytest.mark.parametrize("selection", SELECTIONS, ids=("short", "long"))
def test_alias_templates_name_the_structure_they_select(tmp_path, target, selection):
    values = kernel_values(
        tmp_path,
        SOURCE.replace("SELECTION", selection),
        target,
        [("f", [0.0] * 8), ("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])],
        groups=2,
    )
    assert values[0] == [10.0, 8.0, 6.0, 4.0, 45.0, 40.0, 35.0, 30.0]
