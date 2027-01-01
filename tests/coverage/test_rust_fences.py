"""A zero marker alone cannot distinguish an ordered Rust shader from an empty one."""

from dataclasses import replace

import pytest

from tools.coverage import execution, lowering, memory_fences, probes, runner
from tools.coverage.model import VOID, Feature, Result, Signature

VULKAN = "vulkan-lavapipe"
ALL = "all_memory_barrier"
CONTROL = "subgroup_barrier"

# Both compiler paths have a bounds check. The barrier must dominate it.
MODULE = """OpCapability Shader
OpCapability VulkanMemoryModel
OpCapability VulkanMemoryModelDeviceScope
OpExtension "SPV_KHR_vulkan_memory_model"
OpMemoryModel Logical Vulkan
OpEntryPoint GLCompute %entry "probe" %id
OpExecutionMode %entry LocalSize 1 1 1
OpDecorate %id BuiltIn GlobalInvocationId
OpDecorate %array ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out Binding 1
OpDecorate %out DescriptorSet 0
%u = OpTypeInt 32 0
%vec = OpTypeVector %u 3
%input = OpTypePointer Input %vec
%void = OpTypeVoid
%func = OpTypeFunction %void
%id = OpVariable %input Input
%array = OpTypeRuntimeArray %u
%base = OpTypePointer StorageBuffer %array
%block = OpTypeStruct %array
%output = OpTypePointer StorageBuffer %block
%out = OpVariable %output StorageBuffer
%zero = OpConstant %u 0
%scope = OpConstant %u {scope}
%order = OpConstant %u {order}
%bool = OpTypeBool
%word = OpTypePointer StorageBuffer %u
%entry = OpFunction %void None %func
%start = OpLabel
%vector = OpLoad %vec %id
%slice = OpInBoundsAccessChain %base %out %zero
%n = OpArrayLength %u %out 0
%x = OpCompositeExtract %u %vector 0
{barrier}
%ok = OpULessThan %bool %x %n
OpSelectionMerge %done None
OpBranchConditional %ok %yes %no
%yes = OpLabel
OpBranch %done
%no = OpLabel
OpReturn
%done = OpLabel
%index = OpIAdd %u %zero %x
%p = OpInBoundsAccessChain %word %slice %index
OpStore %p %zero
OpReturn
OpFunctionEnd
"""
MEMORY = "OpMemoryBarrier %scope %order"
SYNC = "OpControlBarrier %scope %scope %order"


def _check(program, name=ALL):
    return memory_fences.spirv(program, name, native=False)


@pytest.mark.parametrize(
    "name,barrier,scope,order",
    [
        (ALL, MEMORY, 1, 2376),
        ("device_memory_barrier", MEMORY, 1, 2120),
        ("workgroup_memory_barrier", MEMORY, 2, 264),
        ("memory_barrier", MEMORY, 3, 72),
        ("subgroup_memory_barrier", MEMORY, 3, 2376),
        ("subgroup_memory_barrier_buffer", MEMORY, 3, 72),
        ("subgroup_memory_barrier_image", MEMORY, 3, 2056),
        ("subgroup_memory_barrier_shared", MEMORY, 3, 264),
        ("control_barrier", SYNC, 3, 0),
        (CONTROL, SYNC, 3, 2376),
    ],
)
def test_exact_barrier_on_the_executed_path(name, barrier, scope, order):
    program = MODULE.format(barrier=barrier, scope=scope, order=order)
    assert memory_fences.spirv(program, name, native=True) is True
    assert _check(program, name) is True
    assert _check(program.replace(barrier, ""), name) is False
    assert (
        _check(
            program.replace(barrier, "").replace("OpStore", barrier + "\nOpStore"), name
        )
        is None
    )
    if barrier == SYNC:
        assert _check(program.replace(SYNC, MEMORY), name) is False
    if order:
        for weaker in (0, order - 6, order - 4):
            assert (
                _check(MODULE.format(barrier=barrier, scope=scope, order=weaker), name)
                is False
            )


def test_weak_fence_is_distinct_from_unproven_code():
    native = MODULE.format(barrier=MEMORY, scope=1, order=2376)
    assert _check(native.replace("2376", "2120")) is False
    assert _check(native.replace("2376", "264")) is False
    assert _check(native.replace("%u 1\n", "%u 3\n")) is False
    assert _check(native, "workgroup_memory_barrier") is None
    for old, new in (
        ("Binding 1", "Binding 0"),
        ("DescriptorSet 0", "DescriptorSet 1"),
        ("Offset 0", "Offset 4"),
        ("ArrayStride 4", "ArrayStride 8"),
        ("LocalSize 1", "LocalSize 2"),
        ("%vector 0", "%vector 1"),
        ("%u %out 0", "%u %id 0"),
        ("%ok %yes %no", "%ok %no %yes"),
        ("%zero %x", "%x %x"),
        ("%slice %index", "%slice %zero"),
        ("OpStore %p %zero", "OpStore %p %zero\nOpStore %p %zero"),
        (MEMORY, "OpBranch %done"),
        (MEMORY, MEMORY + "\n" + MEMORY),
        ("%scope %order", "%scope %x"),
    ):
        assert old in native
        assert _check(native.replace(old, new)) is None


def test_generic_barriers_require_the_verified_scope_and_memory_order():
    from tools.coverage.features import rust

    declarations = """
pub fn control_barrier<const EXECUTION: u32, const MEMORY: u32, const SEMANTICS: u32>() {}
pub fn memory_barrier<const MEMORY: u32, const SEMANTICS: u32>() {}
"""
    features = rust.arch({"barrier": declarations}, set())
    assert {f.name for f in features} == {"control_barrier", "memory_barrier"}
    for feature in features:
        row = Result(feature, "input", "supported")
        assert memory_fences.applies(row)
        for old, new in (("Subgroup", "Workgroup"), ("Semantics::", "Other::")):
            changed = replace(feature, spelling=feature.spelling.replace(old, new))
            assert not memory_fences.applies(replace(row, feature=changed))


def _roundtrip():
    feature = Feature(
        "rust",
        "function",
        CONTROL,
        Signature(VOID, ()),
        group="arch",
        crossgl="subgroupBarrier",
    )
    native = probes.build(feature, "rust").source
    cgl = runner.translate(native, ".rs", "cgl", "rust")
    translated = runner.translate(cgl, ".cgl", "rust", "cgl")
    return Result(feature, "input", "supported", sources=(native, translated))


def test_omitting_the_dummy_input_is_specific_to_the_original_rust_probe():
    row = _roundtrip()
    assert execution.input_buffers(row.sources[0]) == ("fin",)
    assert execution.input_buffers(row.sources[1]) == ()
    assert execution.executable(row)
    assert memory_fences.applies(replace(row, direction="output"))
    for bad in (
        replace(row, reference=True),
        replace(row, into="slang", direction="pair"),
        replace(row, feature=replace(row.feature, stage="fragment")),
        replace(row, feature=replace(row.feature, target="another")),
        replace(row, feature=replace(row.feature, group="other")),
        replace(row, feature=replace(row.feature, crossgl="memoryBarrier")),
        replace(row, feature=replace(row.feature, spelling="subgroup_memory_barrier")),
    ):
        assert not memory_fences.applies(bad)
    assert not execution.executable(
        replace(
            row,
            sources=(
                row.sources[0].replace("fin: &[f32]", "fin: &[u32]"),
                row.sources[1],
            ),
        )
    )


def test_matching_declared_inputs_do_not_authorize_an_unknown_barrier():
    row = _roundtrip()
    source = row.sources[0]
    unknown = replace(
        row,
        feature=replace(row.feature, group="other"),
        sources=(source, source),
        runtime=VULKAN,
    )
    assert execution.executable(unknown)
    assert not execution.executable(replace(unknown, sources=row.sources))
    [checked], used = execution.run([unknown], VULKAN, workers=1)
    assert not used and not checked.runtime and not checked.withheld


def test_a_disabled_or_ineligible_replay_has_no_device_credit():
    previous = replace(_roundtrip(), runtime=VULKAN)
    rows = [
        previous,
        replace(previous, sources=()),
        replace(previous, feature=replace(previous.feature, target="other")),
    ]
    checked, used = execution.run(rows, "none", workers=1)
    assert not used and all(not row.runtime for row in checked)


def test_lavapipe_requires_the_barrier_and_the_original_marker(monkeypatch):
    from tests.conformance import runtimes

    if not lowering.can_lower("rust") or not runtimes.provision(VULKAN).available:
        pytest.skip("requires rust-gpu and lavapipe")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    row = _roundtrip()
    native, target = row.sources
    sync = "spirv_std::arch::subgroup_barrier();"
    memory = target.replace(sync, "spirv_std::arch::subgroup_memory_barrier();")
    wrong = target.replace("] = 0;", "] = 1;")
    missing = target.replace(sync, "")
    broken = native.replace("] = 0;", "] = 1;")
    assert len({target, memory, wrong, missing}) == 4 and broken != native
    cases = [
        row,
        *(
            replace(row, sources=pair)
            for pair in (
                (native, memory),
                (native, wrong),
                (native, missing),
                (broken, missing),
            )
        ),
    ]
    (valid, partial, marker, dropped, guard), _ = execution.run(
        cases, VULKAN, workers=1
    )
    assert valid.outcome == "supported" and valid.runtime == VULKAN
    for withheld in (partial, dropped):
        assert (
            withheld.outcome == "wrong"
            and not withheld.runtime
            and withheld.withheld == VULKAN
        )
        assert execution.failure(withheld.detail) == execution.LOST_SUBGROUP
    assert (
        marker.runtime == VULKAN
        and execution.failure(marker.detail) == execution.DIVERGED
    )
    assert not guard.runtime and "native probe diverged" in guard.unrun
