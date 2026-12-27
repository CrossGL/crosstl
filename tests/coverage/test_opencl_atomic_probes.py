"""The order and scope of native OpenCL atomics and their CrossGL counterparts."""

import pytest

from tools.coverage import probes, runner
from tools.coverage.features import opencl

HEADER = """
// OpenCL v2.0 s6.13.11 - Atomics Functions
int __ovld atomic_fetch_add(volatile atomic_int *, int);
int __ovld atomic_fetch_add_explicit(volatile atomic_int *, int, memory_order);
int __ovld atomic_load_explicit(volatile atomic_int *, memory_order, memory_scope);
bool __ovld atomic_compare_exchange_strong_explicit(volatile atomic_int *, int *, int, memory_order, memory_order);
bool __ovld atomic_compare_exchange_weak_explicit(volatile atomic_int *, int *, int, memory_order, memory_order);
void __ovld atomic_flag_clear_explicit(volatile atomic_flag *, memory_order);
bool __ovld atomic_flag_test_and_set_explicit(volatile atomic_flag *, memory_order);
// OpenCL v1.1 s6.11.1, v1.2 s6.12.11 - Atomic Functions
int __ovld atomic_inc(volatile __global int *);
int __ovld atom_dec(volatile __global int *);
int __ovld atomic_sub(volatile __global int *, int);
void __ovld read_mem_fence(cl_mem_fence_flags);
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


@pytest.mark.parametrize("strength", ["strong", "weak"])
def test_compare_exchange_reads_expected_before_overwriting_it(strength):
    name = f"atomic_compare_exchange_{strength}_explicit"
    native = probes.build(FEATURES[name], "opencl")
    probe = probes.build(FEATURES[name], "crossgl")
    assert "int a1 = iin[i + 0u];" in native.source
    orders = "memory_order_relaxed, memory_order_relaxed"
    assert f"{name}(&outp[i], &a1, a2, {orders})" in native.source
    assert "int a1 = iin[i + 0u];" in probe.source
    assert "atomicCompSwap(outp[i], a1, a2)" in probe.source
    generated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
    assert "atomic_compare_exchange_strong_explicit(" in generated
    assert f"&expected, desired, {orders}, memory_scope_device" in generated
    assert "&outp[i], a1, a2)" in generated
    assert "return expected;" in generated


@pytest.mark.parametrize(
    "name,spelling",
    [
        ("atomic_fetch_add_explicit", "atomicAdd(outp[i], a1)"),
        ("atomic_flag_clear_explicit", "atomicStore(outp[i], 0)"),
        ("atomic_flag_test_and_set_explicit", "atomicExchange(outp[i], 1)"),
        ("atomic_inc", "atomicAdd(outp[i], 1)"),
        ("atom_dec", "atomicSub(outp[i], 1)"),
        ("atomic_sub", "atomicSub(outp[i], a1)"),
        ("read_mem_fence", "memoryBarrierShared()"),
    ],
)
def test_opencl_atomic_counterparts(name, spelling):
    assert spelling in probes.build(FEATURES[name], "crossgl").source


def test_order_and_scope_cannot_be_silently_discarded():
    # The implicit order is sequentially consistent, and the explicit scope probe uses workgroup scope.
    for name in ("atomic_fetch_add", "atomic_load_explicit"):
        assert FEATURES[name].counterpart is None


def test_a_stronger_memory_order_cannot_reuse_relaxed_counterparts(monkeypatch):
    monkeypatch.setitem(opencl.ENUMERATIONS, "memory_order", "memory_order_seq_cst")
    features = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}
    assert features["atomic_fetch_add_explicit"].counterpart is None
    assert features["atomic_compare_exchange_strong_explicit"].counterpart is None
