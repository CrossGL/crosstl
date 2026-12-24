"""A call that binds references to shared elements is written as the body of the function."""

import re

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
#include <cuda_runtime.h>
template <typename T> static inline __device__ void exchange(T& a, T& b) { T tmp = a; a = b; b = tmp; }
__device__ void grow(float& low, float& high, const float by, int n) {
  float col = by * 2.0f;
  for (int i = 0; i < n; i++) { low -= col; high += low; }
}
__global__ void sort_step(unsigned* keys, float* bounds, int n) {
  __shared__ int tile[64];
  unsigned* row = keys + 4;
  int col = threadIdx.x;
  int other = col ^ 1;
  float tmp = 1.0f;
  if (col < n) exchange(row[col], row[other]);
  else { exchange(tile[col], tile[other + 1]); }
  for (int q = 0; q < 2; ++q) grow(bounds[col], bounds[col + q], bounds[0] * tmp, q);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "program.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_the_body_names_the_elements(tmp_path):
    code = _translate(tmp_path, SOURCE, "cgl")
    kernel = code[code.index("fn sort_step") :]
    assert "exchange" not in kernel and "grow" not in kernel
    assert re.search(
        r"var (tmp_+): u32 = row\[col\];\s*row\[col\] = row\[other\];\s*row\[other\] = \1;",
        kernel,
    )
    assert re.search(r"var tmp_+: i32 = tile\[col\];", kernel)
    # ``col`` and ``n`` of the function are other variables than those of the kernel.
    assert re.search(r"var col_+: f32 = \(by_ \* 2\.0f\);", kernel)
    assert re.search(r"bounds\[col\] -= col_+;", kernel)


@pytest.mark.parametrize(
    "target",
    ["hlsl", "glsl", "cuda", "hip", "rust", "mojo", "wgsl", "spirv"],
)
def test_every_target_takes_it(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "function, call",
    [
        # The index changes with the first write.
        ("void f(int& a, int& b) { a = 1; b = 2; }", "f(d[d[0]], d[1]);"),
        # The function returns early.
        (
            "void f(int& a, int& b) { if (a > 0) return; b = 2; a = 1; }",
            "f(d[0], d[i]);",
        ),
        # The call is part of an expression.
        ("int f(int& a, int& b) { a = 1; b = 2; return 3; }", "i = f(d[0], d[i]);"),
    ],
)
def test_any_other_call_stays_refused(tmp_path, function, call):
    source = (
        f"#include <cuda_runtime.h>\n__device__ {function}\n"
        f"__global__ void k(int* d) {{ int i = threadIdx.x; {call} }}\n"
    )
    with pytest.raises(Exception, match="by reference|binds a reference"):
        _translate(tmp_path, source, "cgl")
