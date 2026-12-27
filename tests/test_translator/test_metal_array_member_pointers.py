"""Array members of structures passed to functions that take pointers, in Metal output."""

import pytest

import crosstl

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
