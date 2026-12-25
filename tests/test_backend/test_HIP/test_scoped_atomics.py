"""Clang's ``__hip_atomic_*`` built-ins, which name a memory order and a scope."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """#include <hip/hip_runtime.h>
__global__ void k(unsigned* h, int* m) {
  unsigned old = __hip_atomic_fetch_add(&h[1], 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_fetch_max(m + 1, -3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  __hip_atomic_store(m, (int)old, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  h[0] = __hip_atomic_load(h + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  h[2] = __hip_atomic_exchange(&h[3], 8u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_relaxed_atomics(tmp_path, target):
    buffers = [("I", [0, 5, 0, 3]), ("i", [0, -9])]
    found = kernel_values(tmp_path, KERNEL, target, buffers, 1, suffix=".hip")
    assert found == [[7, 7, 3, 8], [5, -3]]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    (
        ("2u, __ATOMIC_RELAXED", "2u, __ATOMIC_SEQ_CST", "memory order"),
        ("SCOPE_WORKGROUP", "SCOPE_SYSTEM", "whole system"),
        ("fetch_max", "fetch_nand", "no atomic function"),
    ),
)
def test_other_forms_are_refused(tmp_path, old, new, message):
    path = tmp_path / "kernel.hip"
    path.write_text(KERNEL.replace(old, new))
    with pytest.raises(ValueError, match=message):
        crosstl.translate(str(path), backend="vulkan", format_output=False)
