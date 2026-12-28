"""Pointer parameters passed by reference in CUDA and HIP output, and widening integer casts in Rust output."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

CURSOR = """
static float next(thread const float*& p) { return *p++; }
static void move(thread float*& p) { ++p; *p = 3; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[5] = {1, 2, 3, 4, 5}; thread const float* p = v + min(i, 1u); thread float* q = v;
  move(q); move(q); out[i] = next(p) + next(p) * 10 + *q;
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_function_moves_the_pointer_of_its_caller(tmp_path, target):
    path = tmp_path / "program.metal"
    path.write_text(CURSOR)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "next(const float*& p)" in code and "move(float*& p)" in code
    assert "const const" not in code and "cgl_out_" not in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


WIDENING = """__global__ void k(const signed char* a, const unsigned char* b, const short* c, const unsigned int* d,
                                 const int* e, int* o, long long* p) {
  int s = 0; unsigned int u = b[2]; unsigned short h = a[1];
  o[0] = b[0]; o[1] = (int)(unsigned int)a[1]; o[2] = (unsigned int)c[0]; o[3] = h; s += b[1]; o[4] = s;
  o[5] = (int)b[1] * 2; o[6] = u + a[0]; o[7] = max((int)b[0], 3);
  p[0] = d[0]; p[1] = (unsigned long long)e[0]; p[2] = (long long)d[1] + 1; p[3] = (unsigned long long)c[0];
  p[4] = b[0]; p[5] = (unsigned long long)a[0]; p[6] = (int)b[3];
}"""


@pytest.mark.parametrize("target", ["rust", "slang"])
def test_a_wider_integer_of_another_sign_keeps_the_value(tmp_path, target):
    """rust-gpu extends by the sign of the type it converts to, so ``250u8 as i32`` was -6."""
    buffers = [
        *(("b", [-3, -4, 5, 6]), ("B", [250, 251, 252, 253]), ("h", [-300, 7])),
        *(("I", [4000000000, 4294967295]), ("i", [-5, 1]), ("i", [0] * 8)),
        ("q", [0] * 7),
    ]
    values = kernel_values(tmp_path, WIDENING, target, buffers, 1, suffix=".cu")
    assert values[5] == [250, -4, -300, 65532, 251, 502, 249, 250]
    assert values[6] == [4000000000, -5, 4294967296, -300, 250, -3, 253]


def test_rust_widens_before_it_changes_the_sign(tmp_path):
    path = tmp_path / "program.cu"
    path.write_text(WIDENING)
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "((b[0 as usize] as u32) as i32)" in code.replace("b[0]", "b[0 as usize]")
    assert "as i64) as u64)" in code
