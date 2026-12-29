"""Array members of structures passed to functions that take pointers, in Metal output."""

import pytest

import crosstl
from tests.metal_compute_dispatch import dispatch_word_buffer

SOURCE = """
struct Row { float cells[4]; };
struct State { unsigned char data[8]; int n; float m[2][4]; Row rows[2]; };
__device__ void fill(unsigned char* d, int n) { for (int i = 0; i < n; ++i) d[i] = i; }
__device__ float sum(const float* w) { return w[0] + w[3]; }
__device__ float run(State* c, State& other) {
  fill(c->data, 8);
  fill(other.data + 2, 4);
  return sum(c->m[1]) + sum(c->rows[1].cells) + sum((*c).rows[0].cells + 0);
}
__global__ void k(State* states, float* o) { State s = states[1]; o[0] = run(&states[0], s) + run(&s, s) + sum(states->m[0]); }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_the_array_is_in_the_memory_of_its_structure(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCE)
    code = "".join(
        crosstl.translate(str(path), backend="metal", format_output=False).split()
    )
    # One copy of each function for each memory that its callers pass.
    assert "(deviceuchar*d,intn)" in code and "(threaduchar*d,intn)" in code
    assert "(devicefloat*w)" in code and "(threadfloat*w)" in code
    assert "ptr<" not in code


PACKED = """
struct Block { int start; unsigned char scales[12]; };
__device__ int word(const int *scales, int index) { return scales[index]; }
__global__ void unpack(const char *input, int *out) {
    int i = int(threadIdx.x);
    const Block *record = (const Block *) input + i;
    const int *scales = (const int *) record->scales;
    out[i] = word(scales, i % 3);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_array_member_view_through_a_local_record_pointer(tmp_path, suffix):
    path = tmp_path / f"packed{suffix}"
    path.write_text(PACKED)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "const device Block* record" in code
    assert (
        "const device int* scales = reinterpret_cast<const device int*>(record->scales);"
        in code
    )
    assert "int word(const device int* scales, int index)" in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_write_via_the_array_changes_only_the_selected_word(tmp_path, suffix):
    path = tmp_path / f"update{suffix}"
    path.write_text("""
struct Block { int start; int scales[3]; };
__global__ void update(Block *blocks) {
    Block *record = blocks + 1;
    int *scales = record->scales;
    scales[1] = 2 * scales[0] + scales[2];
}
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    words = [-7, -11, -13, -17, 100, 7, 13, -9, 104]
    result = dispatch_word_buffer(
        code, tmp_path, words, "CROSSTL_REQUIRE_REFERENCE_ALIASING_EXECUTION"
    )
    assert result == [-7, -11, -13, -17, 100, 7, 5, -9, 104]
