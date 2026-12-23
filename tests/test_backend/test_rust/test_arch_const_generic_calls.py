"""Rust input maps spirv_std::arch calls with const generic scope and semantics arguments."""

from tests.test_backend.test_rust.test_entry_resources import kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import translate

SCOPE = "{ spirv_std::memory::Scope::Workgroup as u32 }"
SEMANTICS = "{ spirv_std::memory::Semantics::NONE.bits() }"


def test_control_barrier_is_a_workgroup_barrier():
    source = kernel("", f"    control_barrier::<{SCOPE}, {SCOPE}, {SEMANTICS}>();")
    crossgl = translate(source, "cgl")
    assert "workgroupBarrier();" in crossgl
    assert " as u32" not in crossgl
