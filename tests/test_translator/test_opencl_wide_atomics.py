"""OpenCL C output: atomic functions of 64-bit integers (cl_khr_int64_base_atomics and its extended companion)."""

import pytest

import crosstl
from tools.coverage import validators

KERNEL = """
__global__ void count(unsigned long long* o, long long* s) {
  __shared__ unsigned long long w;
  w = 1;
  unsigned long long old = atomicCAS(o, 0ull, 9ull);
  atomicAdd(o + 1, old);
  atomicAdd(&w, 3ull);
  %s
}
"""


@pytest.mark.parametrize(
    "more, extended",
    (("atomicExch(o + 2, 7ull);", False), ("atomicMax(s, -3ll);", True)),
)
def test_wide_atomics_name_their_extensions(tmp_path, more, extended):
    path = tmp_path / "count.cu"
    path.write_text(KERNEL % more)
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable" in code
    assert ("cl_khr_int64_extended_atomics" in code) == extended
    assert "atom_cmpxchg(&o[0], 0UL, 9UL)" in code
    assert ("atom_max(" if extended else "atom_xchg(") in code
    if not validators.missing("opencl"):
        verdict = validators.validate("opencl", code)
        assert verdict.accepted, verdict.log


def test_narrow_atomics_need_no_extension(tmp_path):
    path = tmp_path / "count.cu"
    path.write_text("__global__ void count(unsigned* o) { atomicAdd(o, 1u); }")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "atomic_fetch_add_explicit(" in code and "int64" not in code
    assert "memory_order_relaxed, memory_scope_device" in code
