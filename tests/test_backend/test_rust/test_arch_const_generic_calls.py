"""Rust input maps spirv_std::arch calls with const generic scope and semantics arguments."""

from tests.test_backend.test_rust.test_entry_resources import kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import translate

WORKGROUP = "{ spirv_std::memory::Scope::Workgroup as u32 }"
SUBGROUP = "{ spirv_std::memory::Scope::Subgroup as u32 }"
NONE = "{ spirv_std::memory::Semantics::NONE.bits() }"
WORKGROUP_MEMORY = "{ spirv_std::memory::Semantics::WORKGROUP_MEMORY.bits() }"
UNIFORM_MEMORY = "{ spirv_std::memory::Semantics::UNIFORM_MEMORY.bits() }"


def barrier(scope, semantics):
    source = kernel("", f"    control_barrier::<{scope}, {scope}, {semantics}>();")
    return translate(source, "cgl")


def test_control_barrier_without_memory_is_an_execution_barrier():
    crossgl = barrier(WORKGROUP, NONE)
    assert "workgroupExecutionBarrier();" in crossgl
    assert " as u32" not in crossgl


def test_control_barrier_with_workgroup_memory_is_a_workgroup_barrier():
    assert "workgroupBarrier();" in barrier(WORKGROUP, WORKGROUP_MEMORY)


def test_subgroup_control_barrier_stays_in_the_subgroup():
    assert "subgroupExecutionBarrier();" in barrier(SUBGROUP, NONE)


def test_control_barrier_ordering_storage_buffers_is_not_widened():
    try:
        crossgl = barrier(WORKGROUP, UNIFORM_MEMORY)
    except Exception:
        return
    assert "workgroupBarrier();" not in crossgl
    assert "workgroupExecutionBarrier();" not in crossgl


def test_atomic_compare_exchange_puts_the_comparator_first():
    source = kernel(
        "",
        "    atomic_compare_exchange::<u32, { 1 }, { 0 }, { 0 }>(&mut data[0], 7, 3);",
    )
    crossgl = translate(source, "cgl")
    assert "atomicCompareExchange(data[0], 3, 7)" in crossgl.replace("3u", "3").replace(
        "7u", "7"
    )
