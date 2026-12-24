"""``atomicCompareExchangeWeak`` on group-shared variables in HLSL output.

The generator found the storage of a buffer element or of a group-shared array element, and refused a group-shared
scalar, or a member of a group-shared structure: "requires writable buffer or groupshared storage".
"""

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

SOURCE = """shader P {
    struct Slot { int state; uint owners[3]; };
    RWStructuredBuffer<int> o @binding(0);
    shared int cell; shared int cells[4]; shared Slot slot; shared Slot slots[2]; shared float weight;
    compute { @numthreads(1, 1, 1) void main() {
        uint i = gl_GlobalInvocationID.x;
        atomicStore(cell, 3); atomicStore(cells[2], 4); atomicStore(slot.state, 7);
        atomicStore(slots[1].owners[i], 1u); weight = 0.5;
        int a = 3; uint w = 1u; float f = 0.25;
        bool first = atomicCompareExchangeWeak(cell, a, 20);
        bool second = atomicCompareExchangeWeak(cells[2], a, 21);
        bool third = atomicCompareExchangeWeak(slot.state, a, 22);
        bool fourth = atomicCompareExchangeWeak(slots[1].owners[i], w, 5u);
        bool fifth = atomicCompareExchangeWeak(weight, f, 1.5);
        o[i] = (first ? 1 : 0) + (second ? 2 : 0) + (third ? 4 : 0) + (fourth ? 8 : 0) + (fifth ? 16 : 0)
            + 100 * a + 1000 * atomicLoad(cell) + 100000 * int(atomicLoad(slots[1].owners[i]))
            + 1000000 * int(f * 4.0);
    } }
}
"""


def translate(tmp_path, source=SOURCE, suffix="cgl"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_group_shared_scalars_and_members_are_compared_and_exchanged(tmp_path):
    code = translate(tmp_path)
    for place in (
        "cell",
        r"cells\[\w+\]",
        r"slot\.state",
        r"slots\[\w+\]\.owners\[\w+\]",
        "weight",
    ):
        assert re.search(
            rf"InterlockedCompareExchange(FloatBitwise)?\({place}, ", code
        ), code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log


def test_a_function_scope_threadgroup_atomic_is_compared_and_exchanged(tmp_path):
    code = translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    threadgroup atomic_int cell;
    int expected = 3;
    o[i] = atomic_compare_exchange_weak_explicit(&cell, &expected, 20, memory_order_relaxed, memory_order_relaxed);
}
""",
        "metal",
    )
    (name,) = re.findall(r"groupshared int (\w+);", code)
    assert f"InterlockedCompareExchange({name}, " in code


def test_group_shared_exchanges_have_the_right_results_on_vulkan(tmp_path):
    # DXC's SPIR-V output has no InterlockedCompareExchangeFloatBitwise.
    code = translate(
        tmp_path,
        SOURCE.replace("atomicCompareExchangeWeak(weight, f, 1.5)", "weight > f"),
    )
    if not (validators.available("hlsl") and validators.command("spirv-as")):
        pytest.skip("no compiler for hlsl is installed")
    (tmp_path / "program.spvasm").write_text(
        execution.as_spirv("hlsl", code), encoding="utf-8"
    )
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
    # The first and fourth exchange; the second and the third find another value and leave 4, then 7, in ``a``.
    wanted = 1 + 8 + 16 + 700 + 20_000 + 500_000 + 1_000_000
    assert run_compute(tmp_path, binary, [("i", [0, 0])]) == [[wanted, wanted]]
