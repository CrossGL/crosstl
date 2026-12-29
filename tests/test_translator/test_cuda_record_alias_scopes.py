"""Resolve qualified static names using the alias visible at the point of use."""

import pytest

from tests.kernel_value_helpers import kernel_values

ALIAS_PER_INSTANCE = """
template<int R, int C> struct Tile {
    static constexpr int ne = R * C;
    static __device__ int get_i(int n) { return n + R; }
};
template<int R> static __device__ int sized(int x) {
    typedef Tile<R, 4> tile_C;
    int d[2][tile_C::ne/2][3];
    d[1][tile_C::ne/2-1][2] = x;
    return d[1][tile_C::ne/2-1][2] + tile_C::ne;
}
__global__ void eval(int *out) {
    out[0] = sized<4>(5);
    out[1] = sized<8>(7);
}
"""

STATIC_CALL = """
template<int R> struct Tile {
    static constexpr int ne = R;
    static __device__ int get_i(int n) { return n + R; }
};
__global__ void eval(int *out) {
    using A = Tile<5>;
    int d[A::ne];
    d[A::ne-1] = A::get_i(7);
    out[0] = d[A::ne-1];
}
"""

ALIAS_CHAIN = """
template<int R> struct Tile { static constexpr int ne = R; };
__global__ void eval(int* out) {
    typedef Tile<3> A;
    using B = A;
    int pad[B::ne];
    pad[2] = A::ne + B::ne;
    out[0] = pad[2];
}
"""

NESTED_BLOCK = """
template<int R> struct Tile { static constexpr int ne = R; };
__global__ void eval(int *out) {
    using Same = Tile<3>;
    if (out[0] == 0) {
        using Same = Tile<5>;
        out[0] = Same::ne;
    }
    out[1] = Same::ne;
}
"""

AFTER_DECLARATION = """
template<int R> struct Tile { static constexpr int ne = R; };
using A = Tile<9>;
__global__ void eval(int *out) {
    out[0] = A::ne;
    using A = Tile<3>;
    out[1] = A::ne;
}
"""

ONLY_METHOD = """
struct R {
    __device__ static int offset(int i) { return i + 5; }
};
__global__ void eval(int* out) {
    using Alias = R;
    out[0] = Alias::offset(2);
}
"""

PLAIN_STRUCT = """
struct R {
    static constexpr int ne = 4;
    __device__ static int offset(int i) { return i + ne; }
};
__global__ void eval(int* out) {
    typedef R Alias;
    int values[Alias::ne];
    values[Alias::ne - 1] = Alias::offset(3);
    out[0] = values[3];
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (ALIAS_PER_INSTANCE, [21, 39]),
        (STATIC_CALL, [12]),
        (ALIAS_CHAIN, [6]),
        (PLAIN_STRUCT, [7]),
        (ONLY_METHOD, [7]),
        (NESTED_BLOCK, [5, 3]),
        (AFTER_DECLARATION, [9, 3]),
    ],
)
def test_local_qualified_members(tmp_path, source, expected, suffix, target):
    values = kernel_values(
        tmp_path, source, target, [("i", [0] * len(expected))], 1, suffix=suffix
    )
    assert list(values[0]) == expected


@pytest.mark.parametrize("inner", ["int", "array", "pointer"])
def test_alias_chain_cannot_reopen_a_shadowed_record(inner):
    from crosstl.backend.common_ast import TypeAliasNode
    from crosstl.backend.CUDA.record_templates import rewrite_text

    shadow = {
        "int": TypeAliasNode("int", "R"),
        "array": TypeAliasNode("Tile", "R", array_sizes=["4"]),
        "pointer": TypeAliasNode("Tile", "R", declarator_type_suffix="*"),
    }
    body = [
        TypeAliasNode("R", "Outer"),
        [shadow[inner], TypeAliasNode("R", "Local"), "Local::ne"],
        TypeAliasNode("R", "After"),
        "After::ne + Outer::ne",
    ]
    rewrite_text(body, str, record_names={"R", "Tile"})
    assert body[1][-1] == "Local::ne"
    assert body[-1] == "R::ne + R::ne"
