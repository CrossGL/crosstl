"""Rust input writes rust-gpu's spirv_std::arch functions as CrossGL built-ins, and refuses the inexact ones.

Each kernel calls the functions the way spirv-std declares them (crates/spirv-std/src/arch): the subgroup
operations by operand kind, and the scopes, memory semantics, cluster sizes and lanes as constant generic arguments.
The round trips write the CrossGL back to Rust, which is compiled with rust-gpu when a build is configured
(``CROSSTL_COVERAGE_RUST_GPU``).
"""

from __future__ import annotations

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from crosstl.backend.Rust.spirv_arch_calls import constant_generic_value
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)

PRELUDE = """#![no_std]
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;
"""
RELAXED = "{ Scope::Device as u32 }, { Semantics::NONE.bits() }"


def kernel(body: str, element: str = "u32", items: str = "") -> str:
    return PRELUDE + items + f"""
#[spirv(compute(threads(64)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] uin: &[{element}],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [{element}],
) {{
    let i = id.x as usize;
{body}
}}
"""


@pytest.mark.parametrize(
    ("function", "builtin"),
    [
        ("subgroup_i_add", "WaveActiveSum"),
        ("subgroup_inclusive_i_mul", "WavePrefixInclusiveProduct"),
        ("subgroup_exclusive_i_add", "WavePrefixSum"),
        ("subgroup_exclusive_u_min", "WavePrefixExclusiveMin"),
        ("subgroup_u_max", "WaveActiveMax"),
        ("subgroup_xor", "WaveActiveBitXor"),
        ("subgroup_broadcast_first", "WaveReadLaneFirst"),
    ],
)
def test_subgroup_operations_are_crossgl_wave_operations(function, builtin, tmp_path):
    source = kernel(f"    let r: u32 = {function}(uin[i]);\n    outp[i] = r;")
    crossgl, _ = round_trip(source, tmp_path)
    assert f"{builtin}(uin[i])" in crossgl
    assert function not in crossgl


def test_float_and_logical_operations_take_their_operand_types(tmp_path):
    source = kernel(
        """    let a: f32 = uin[i];
    let any_negative: bool = subgroup_logical_or(a < 0.0);
    let total: f32 = subgroup_f_add(a);
    outp[i] = if any_negative { total } else { subgroup_inclusive_f_max(a) };""",
        element="f32",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "WaveActiveBitOr((a < 0.0))" in crossgl
    assert "WaveActiveSum(a)" in crossgl
    assert "WavePrefixInclusiveMax(a)" in crossgl


def test_constant_generic_operands_become_arguments(tmp_path):
    source = kernel("""    let a: u32 = uin[i];
    let clustered: u32 = unsafe { subgroup_clustered_i_add::<4, _>(a) };
    let lane0: u32 = unsafe { subgroup_broadcast_const::<_, 0>(a) };
    let swapped: u32 = subgroup_quad_swap::<1, _>(a);
    outp[i] = clustered + lane0 + swapped;""")
    crossgl, _ = round_trip(source, tmp_path)
    assert "WaveClusteredSum(a, 4u)" in crossgl
    assert "subgroupBroadcast(a, 0u)" in crossgl
    assert "QuadReadAcrossY(a)" in crossgl


def test_quad_swap_needs_a_known_direction():
    source = kernel("    outp[i] = subgroup_quad_swap::<3, _>(uin[i]);")
    with pytest.raises(RustImportRefused, match="subgroup_quad_swap"):
        translate(source, "cgl")


def test_atomics_are_relaxed_crossgl_atomics(tmp_path):
    source = kernel(f"""    let v: u32 = uin[i];
    let old: u32 = unsafe {{ atomic_i_add::<_, {RELAXED}>(&mut outp[0], v) }};
    unsafe {{ atomic_u_max::<_, {{ Scope::Subgroup as u32 }}, {{ Semantics::NONE.bits() }}>(&mut outp[1], old) }};
    unsafe {{
        atomic_compare_exchange::<_, {RELAXED}, {{ Semantics::NONE.bits() }}>(&mut outp[2], v, 7)
    }};
    unsafe {{ atomic_i_increment::<_, {RELAXED}>(&mut outp[3]) }};
    unsafe {{ atomic_i_decrement::<_, {RELAXED}>(&mut outp[4]) }};""")
    crossgl, _ = round_trip(source, tmp_path)
    assert (
        "old = atomicAdd(outp[0], v)" in crossgl
        or "uint old = atomicAdd(outp[0], v)" in crossgl
    )
    assert "atomicMax(outp[1], old)" in crossgl
    # spirv-std passes the new value first; CrossGL takes the comparator first.
    assert "atomicCompareExchange(outp[2], 7, v)" in crossgl
    assert "atomicAdd(outp[3], 1u)" in crossgl
    assert "atomicAdd(outp[4], 4294967295u)" in crossgl


def test_signed_atomic_decrement_and_subtraction():
    source = kernel(
        f"""    unsafe {{ atomic_i_decrement::<_, {RELAXED}>(&mut outp[0]) }};
    unsafe {{ atomic_i_sub::<_, {RELAXED}>(&mut outp[1], uin[i]) }};""",
        element="i32",
    )
    crossgl = translate(source, "cgl")
    assert "atomicAdd(outp[0], -1)" in crossgl
    assert "atomicAdd(outp[1], -(uin[i]))" in crossgl


@pytest.mark.parametrize(
    ("generics", "reason"),
    [
        ("_, { Scope::CrossDevice as u32 }, { Semantics::NONE.bits() }", "CrossDevice"),
        (
            "_, { Scope::Device as u32 }, { Semantics::ACQUIRE_RELEASE.bits() }",
            "relaxed",
        ),
        ("_, { Scope::Device as u32 }, { SEMANTICS }", "relaxed"),
        ("_, { Scope::Device as u32 }, { UNKNOWN }", "not constants"),
    ],
)
def test_atomics_that_crossgl_would_weaken_are_refused(generics, reason):
    source = kernel(
        f"    unsafe {{ atomic_i_add::<{generics}>(&mut outp[0], uin[i]) }};",
        items="const SEMANTICS: u32 = Semantics::ACQUIRE.bits() | 0x40;\n",
    )
    with pytest.raises(RustImportRefused, match=reason):
        translate(source, "cgl")


def test_named_scopes_and_semantics(tmp_path):
    """Programs name the scope and semantics they repeat; the constants are the numbers of spirv-std's types."""
    source = kernel(
        """    let old: u32 = unsafe { atomic_load::<_, SCOPE, RELAXED>(&outp[0]) };
    unsafe { atomic_store::<_, { SCOPE }, { RELAXED }>(&mut outp[1], old) };""",
        items="""const SCOPE: u32 = Scope::Device as u32;
const RELAXED: u32 = Semantics::UNIFORM_MEMORY.bits() | Semantics::NONE.bits();
""",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "const uint SCOPE = 1u;" in crossgl
    assert "const uint RELAXED = 64u;" in crossgl
    assert "atomicLoad(outp[0])" in crossgl
    assert "atomicStore(outp[1], old)" in crossgl


@pytest.mark.parametrize(
    ("call", "builtin"),
    [
        (
            "memory_barrier::<{ Scope::Subgroup as u32 }, "
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() }>()",
            "subgroupMemoryBarrierBuffer",
        ),
        (
            "memory_barrier::<{ Scope::Workgroup as u32 }, "
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::WORKGROUP_MEMORY.bits() }>()",
            "memoryBarrierShared",
        ),
        (
            "control_barrier::<{ Scope::Subgroup as u32 }, { Scope::Subgroup as u32 }, "
            "{ Semantics::NONE.bits() }>()",
            "subgroupExecutionBarrier",
        ),
        (
            "control_barrier::<{ Scope::Workgroup as u32 }, { Scope::Workgroup as u32 }, "
            "{ Semantics::NONE.bits() }>()",
            "workgroupExecutionBarrier",
        ),
        (
            "control_barrier::<{ Scope::Workgroup as u32 }, { Scope::Device as u32 }, "
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() "
            "| Semantics::IMAGE_MEMORY.bits() }>()",
            "DeviceMemoryBarrierWithGroupSync",
        ),
        ("workgroup_memory_barrier()", "memoryBarrierShared"),
        # A statement that orders more than workgroup memory is a fence on each side of the barrier.
        ("all_memory_barrier_with_group_sync()", "workgroupBarrier"),
        ("subgroup_memory_barrier_image()", "subgroupMemoryBarrierImage"),
    ],
)
def test_barriers_are_the_crossgl_barrier_of_the_same_instruction(call, builtin):
    crossgl = translate(kernel(f"    {call};\n    outp[i] = 0;"), "cgl")
    assert f"{builtin}();" in crossgl
    assert "Scope" not in crossgl.split("shader main", 1)[1].split("compute", 1)[1]


@pytest.mark.parametrize(
    ("generics", "reason"),
    [
        (
            "{ Scope::Invocation as u32 }, { Scope::Invocation as u32 }, { Semantics::NONE.bits() }",
            "execution scope Invocation",
        ),
        (
            "{ Scope::Workgroup as u32 }, { Scope::CrossDevice as u32 }, "
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() }",
            "CrossDevice",
        ),
        (
            "{ Scope::Workgroup as u32 }, { Scope::Device as u32 }, "
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() }",
            "sequence of barriers",
        ),
    ],
)
def test_barriers_without_one_crossgl_barrier_are_refused(generics, reason):
    source = kernel(f"    control_barrier::<{generics}>();\n    outp[i] = 0;")
    with pytest.raises(RustImportRefused, match=reason):
        translate(source, "cgl")


def test_shader_clock_scope_selects_the_clock():
    source = kernel("""    let a: u64 = read_clock_khr::<{ Scope::Subgroup as u32 }>();
    let b: UVec2 = read_clock_uvec2_khr::<{ Scope::Device as u32 }>();
    outp[i] = (a as u32) + b.x;""")
    crossgl = translate(source, "cgl")
    assert "clockARB()" in crossgl
    assert "clockRealtime2x32EXT()" in crossgl
    workgroup = kernel(
        "    outp[i] = read_clock_khr::<{ Scope::Workgroup as u32 }>() as u32;"
    )
    with pytest.raises(RustImportRefused, match="subgroup or device scope"):
        translate(workgroup, "cgl")


def test_qualified_paths_and_user_functions():
    source = kernel(
        """    let a: u32 = spirv_std::arch::subgroup_i_add(uin[i]);
    outp[i] = a + subgroup_u_max(uin[i]);""",
        items="fn subgroup_u_max(x: u32) -> u32 { x + 1 }\n",
    )
    crossgl = translate(source, "cgl")
    assert "WaveActiveSum(uin[i])" in crossgl
    # A function of the program keeps its name.
    assert "subgroup_u_max(uin[i])" in crossgl
    assert "WaveActiveMax" not in crossgl


def test_vector_extract_dynamic_indexes_the_vector(tmp_path):
    source = kernel(
        """    let v: Vec3 = Vec3::new(uin[i], uin[i] + 1.0, 2.0);
    outp[i] = unsafe { vector_extract_dynamic(v, (i % 3) as u32) };""",
        element="f32",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "v[uint((i % 3))]" in crossgl or "v[(i % 3)]" in crossgl


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("{ Scope::Subgroup as u32 }", 3),
        ("{ crate::memory::Scope::Device as u32 }", 1),
        (
            "{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::IMAGE_MEMORY.bits() }",
            0x808,
        ),
        ("Semantics::NONE", 0),
        ("4", 4),
        ("0x40u32", 0x40),
        ("{ N }", None),
        ("_", None),
    ],
)
def test_constant_generic_values(text, value):
    assert constant_generic_value(text) == value


def test_results_bound_without_a_type_have_one(tmp_path):
    source = kernel(
        f"""    let old = unsafe {{ atomic_i_add::<_, {RELAXED}>(&mut outp[0], 1) }};
    let sum = subgroup_i_add(old);
    let any = subgroup_any(sum > 4);
    let ballot = subgroup_ballot(any);
    let bits = subgroup_ballot_bit_count(ballot);
    let lane = unsafe {{ vector_extract_dynamic(ballot, 1) }};
    outp[i] = sum + bits + lane;"""
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "auto " not in crossgl
    assert "uint old;" in crossgl
    assert "uint lane;" in crossgl
