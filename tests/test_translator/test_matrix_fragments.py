"""Matrix kernels that hold the two elements of a lane in a vector, as MLX's matrix products and attention do."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tests.test_translator.test_matrix_lane_elements import (
    SOFTWARE,
    A,
    B,
    _project,
    product,
)
from tools.coverage import validators

# A lane holds two numbers of an 8 by 8 block. One ``mma`` takes the vectors, the other the matrices.
BLOCK = """#include <metal_stdlib>
using namespace metal;
template <typename T, int R, int C>
struct Fragment {
    typedef vec<T, 2> frag_type;
    typedef simdgroup_matrix<T, R, C> mat_type;
    static short2 place(ushort lane) {
        const ushort quad = lane / 4;
        const ushort row = (quad & 4) + (lane / 2) % 4;
        const ushort column = (quad & 2) * 2 + (lane % 2) * 2;
        return short2(column, row);
    }
    static void load(thread frag_type& to, const device T* from, int stride) {
        to = frag_type(from[0], from[stride]);
    }
    static void mma(thread frag_type& d, thread frag_type& a, thread frag_type& b, thread frag_type& c) {
        mat_type d_mat, a_mat, b_mat, c_mat;
        reinterpret_cast<thread frag_type&>(a_mat.thread_elements()) = a;
        reinterpret_cast<thread frag_type&>(b_mat.thread_elements()) = b;
        reinterpret_cast<thread frag_type&>(c_mat.thread_elements()) = c;
        mma(d_mat, a_mat, b_mat, c_mat);
        d = reinterpret_cast<thread frag_type&>(d_mat.thread_elements());
    }
    static void mma(thread mat_type& d, thread mat_type& a, thread mat_type& b, thread mat_type& c) {
        simdgroup_multiply_accumulate(d, a, b, c);
    }
};
template <typename T, int N>
struct Tile {
    typedef Fragment<T, 8, 8> Frag;
    typename Frag::frag_type frags[N];
    thread T* elements() { return reinterpret_cast<thread T*>(frags); }
};
"""
PRODUCT = BLOCK + """
kernel void run(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device float* out [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    typedef Fragment<float, 8, 8> Frag;
    const short2 at = Frag::place(lane);
    Tile<float, 2> A, B, C;
    for (short i = 0; i < 2; ++i) {
        Frag::load(A.frags[i], a + at.y * 8 + at.x, 1);
        Frag::load(B.frags[i], b + at.y * 8 + at.x, 1);
        C.frags[i] = float2(float(i));
    }
    for (short i = 0; i < 2; ++i) { Frag::mma(C.frags[i], A.frags[i], B.frags[1 - i], C.frags[i]); }
    for (short i = 0; i < 4; ++i) { C.elements()[i] *= 2.0f; }
    out[at.y * 8 + at.x] = C.elements()[2];
    out[at.y * 8 + at.x + 1] = C.elements()[3];
}
"""


@pytest.mark.parametrize("target", SOFTWARE)
def test_a_product_of_fragments_gives_the_matrix_product(tmp_path, target):
    code = _project(tmp_path, PRODUCT, target)
    buffers = [("f", A), ("f", B), ("f", [0.0] * 64)]
    expected = [2 * value + 2 for value in product(A, B)]
    assert run_code(tmp_path, SOFTWARE[target], code, buffers, 1)[2] == expected


@pytest.mark.parametrize("target,language", SOFTWARE.items())
def test_a_product_of_fragments_needs_no_project_options(tmp_path, target, language):
    source = tmp_path / "kernel.metal"
    source.write_text(PRODUCT)
    code = crosstl.translate(str(source), backend=target, format_output=False)
    # The kernel places the elements by lane, so it runs with subgroups of 32 lanes only.
    assert ("WaveSize(32)" if target == "directx" else "gl_SubgroupSize != ") in code
    if validators.available(language):
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log


ELEMENTS = BLOCK + """
template <typename T> struct Pair { short pad; Tile<T, 3> first; Tile<T, 3> second; };
template <typename T> void change(thread Tile<T, 3>& tile, int n) {
    for (int i = 0; i < n; i++) { tile.elements()[i] = tile.elements()[i] * T(2) + T(i); }
}
kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                uint at [[thread_position_in_grid]]) {
    Pair<float> wide;
    Pair<half> narrow;
    for (int i = 0; i < 3; i++) {
        wide.second.frags[i] = float2(in[2 * i], in[2 * i + 1]);
        narrow.second.frags[i] = half2(wide.second.frags[i]);
        wide.first.frags[i] = float2(0);
        narrow.first.frags[i] = half2(1);
    }
    change(wide.second, 5);
    change(narrow.second, 6);
    thread uint* bits = reinterpret_cast<thread uint*>(wide.second.frags);
    bits[at + 2] ^= 0x80000000u;
    float3 rows[2] = {float3(1, 2, 3), float3(4, 5, 6)};
    reinterpret_cast<thread float*>(rows)[4 + at] = 50;
    for (int i = 0; i < 6; i++) {
        out[i] = wide.second.elements()[i];
        out[6 + i] = float(narrow.second.elements()[i]);
    }
    out[12] = rows[0].x + rows[0].y + rows[0].z;
    out[13] = rows[1].x;
    out[14] = rows[1].y;
    out[15] = rows[1].z;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_elements_of_a_vector_array_are_reached_through_a_scalar_pointer(
    tmp_path, target
):
    buffers = [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ("f", [0.0] * 16)]
    values = kernel_values(tmp_path, ELEMENTS, target, buffers, 1)[1]
    assert values[:6] == [2.0, 5.0, -8.0, 11.0, 14.0, 6.0]
    assert values[6:12] == [2.0, 5.0, 8.0, 11.0, 14.0, 17.0]
    assert values[12:] == [6.0, 50.0, 5.0, 6.0]


NAMES = """#include <metal_stdlib>
using namespace metal;
struct Reader {
    const device float* from;
    float at(int i) const thread { return from[i]; }
    float unused(int i) const thread { return at(i) + at(i + 1); }
};
inline float scaled(float C, int n) { return C * float(n) + C; }
kernel void run(device const float* A [[buffer(0)]], device float* C [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    Reader reader = {A + i};
    C[i] = scaled(reader.at(1), 3);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_value_parameter_may_have_the_name_of_a_buffer(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0]), ("f", [0.0])]
    assert kernel_values(tmp_path, NAMES, target, buffers, 1)[1] == [8.0]
