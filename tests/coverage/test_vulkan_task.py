"""Only a verified producer can drive a Vulkan task payload comparison."""

import os
import re
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    probes,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
    vulkan_task,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize("language", ["glsl", "hlsl", "slang", "spirv", "rust"])
@pytest.mark.parametrize("name", vulkan_task.PROBES)
def test_task_comparisons_require_the_exact_stage_and_profile(language, name):
    feature = construct_feature(language, name)
    profile = rustgpu.TASK_PROFILES[name]
    assert feature.target == (profile if language == "rust" else "")
    row = Result(feature, "output", "supported", sources=("native", "translated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="input"))
    pair = replace(row, direction=PAIR, into="glsl" if language != "glsl" else "spirv")
    assert vulkan_draws.accepts(pair)
    for change in (
        dict(language="wgsl"),
        dict(stage="compute"),
        dict(stage="mesh"),
        dict(category="resource"),
        dict(name="task-local-invocation-id"),
        dict(target="vulkan1.2"),
        dict(target=rustgpu.MESH_CORE),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    assert not vulkan_draws.accepts(replace(pair, into="wgsl"))
    assert not vulkan_draws.accepts(replace(pair, into="rust"))
    if language != "rust":
        to_rust = replace(pair, into="rust", partner_target=profile)
        assert vulkan_draws.accepts(to_rust)
        assert not vulkan_draws.accepts(
            replace(to_rust, partner_target=rustgpu.MESH_CORE)
        )
    else:
        assert not vulkan_draws.supports(replace(feature, target=""))
    assert not vulkan_draws.accepts(replace(row, reference="spirv"))


_MODULE = """OpCapability MeshShadingEXT
OpExtension "SPV_EXT_mesh_shader"
OpMemoryModel Logical GLSL450
OpEntryPoint TaskEXT %entry "start" %payload
OpExecutionMode %entry LocalSize 1 1 1
OpDecorate %size BuiltIn WorkgroupSize
%uint = OpTypeInt 32 0
%void = OpTypeVoid
%type = OpTypeFunction %void
%vec3 = OpTypeVector %uint 3
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%size = OpConstantComposite %vec3 %one %one %one
%record = OpTypeStruct %uint
%ptr = OpTypePointer TaskPayloadWorkgroupEXT %record
%scalar = OpTypePointer TaskPayloadWorkgroupEXT %uint
%payload = OpVariable %ptr TaskPayloadWorkgroupEXT
%entry = OpFunction %void None %type
%label = OpLabel
%leaf = OpAccessChain %scalar %payload %zero
OpStore %leaf %one
OpEmitMeshTasksEXT %one %one %one %payload
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("TaskEXT", "MeshEXT"),
        ("%one %payload\nOpFunctionEnd", "%one\nOpFunctionEnd"),
        ("OpTypeStruct %uint", "OpTypeStruct %uint %uint"),
        ("TaskPayloadWorkgroupEXT %record", "TaskPayloadWorkgroupEXT %uint"),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        (" %payload\nOpExecutionMode", "\nOpExecutionMode"),
        ("OpDecorate %size", "OpDecorate %payload Binding 0\nOpDecorate %size"),
        ("OpDecorate %size", "OpMemberDecorate %record 0 Offset 4\nOpDecorate %size"),
    ],
)
def test_task_rejects_an_incompatible_payload(before, after):
    assert vulkan_task.entry(_MODULE, "task") == "start"
    assert vulkan_draws._supported_module(_MODULE, "", "task")
    assert not vulkan_draws._supported_module(
        _MODULE + "OpCapability Geometry\n", "", "task"
    )
    assert before in _MODULE
    bad = _MODULE.replace(before, after)
    with pytest.raises(InterfaceChanged):
        vulkan_task.entry(bad, "task")


@pytest.mark.parametrize(
    "before,after",
    [
        ("LocalSize 1", "LocalSize 2"),
        ("LocalSize 1 1 1", "LocalSizeId %one %one %one"),
        ("%vec3 %one %one %one", "%vec3 %one %zero %one"),
        ("%payload %zero", "%payload %one"),
        ("OpStore %leaf %one", ""),
        ("OpStore %leaf %one", "%v = OpLoad %uint %leaf\nOpStore %leaf %v"),
        ("OpStore %leaf %one", "OpBranch %other\n%other = OpLabel\nOpStore %leaf %one"),
        ("OpStore %leaf %one", "OpStore %leaf %zero\nOpStore %leaf %one"),
        ("OpEmitMeshTasksEXT %one", "OpEmitMeshTasksEXT %zero"),
        (
            "OpEmitMeshTasksEXT %one",
            "OpEmitMeshTasksEXT %zero %one %one %payload\n%dead = OpLabel\nOpEmitMeshTasksEXT %one",
        ),
    ],
)
def test_unverified_writes_and_launches_cannot_be_submitted(before, after):
    assert before in _MODULE
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_task.entry(_MODULE.replace(before, after), "task")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name,before,after",
    [
        ("task", "payload.value = 1u;", "payload.value = 0u;"),
        ("task-workgroup-id", "gl_WorkGroupID.x", "gl_WorkGroupID.y"),
    ],
)
def test_native_task_frame_is_checked_before_translation(name, before, after):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, target = row.sources
    assert before in source and before in target
    bad = target.replace(before, after)
    unsafe = target.replace("EmitMeshTasksEXT(1u,", "EmitMeshTasksEXT(2u,")
    assert unsafe != target

    def collapsed(text):
        changed = text.replace("Payload payload;", "uint payload;").replace(
            "payload.value", "payload"
        )
        assert changed != text
        return changed

    jobs = [
        row,
        *(
            replace(row, sources=pair)
            for pair in (
                (source, bad),
                (source.replace(before, after), bad),
                (source, unsafe),
                (source, collapsed(target)),
                (collapsed(source), target),
            )
        ),
    ]
    checked, devices = execution.run(jobs, runtime.id, workers=1)
    assert devices == [runtime.id]
    good, wrong, both, unbounded, changed, untrusted = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not unbounded.runtime and "single mesh workgroup" in unbounded.unrun
    assert (
        changed.outcome == "wrong"
        and execution.failure(changed.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_task_launch_cannot_drop_the_written_payload():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    source = runner.run_output(construct_feature("glsl", "task"), "glsl").sources[0]
    text, reason = vulkan_draws._lower("glsl", source, "", "task")
    assert text, reason
    # A payload-free launch is valid in isolation. It cannot supply the
    # mesh reader, even when the producer still writes the right value.
    missing, edits = re.subn(r"(OpEmitMeshTasksEXT(?: %\w+){3}) %\w+", r"\1", text)
    assert edits == 1
    feature = construct_feature("spirv", "task")
    jobs = [
        Result(feature, "output", "supported", sources=pair)
        for pair in ((text, text), (text, missing), (missing, text))
    ]
    (good, broken, untrusted), devices = execution.run(jobs, runtime.id, workers=1)
    assert devices == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        broken.outcome == "wrong"
        and execution.failure(broken.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.parametrize("name", rustgpu.TASK_PROFILES)
def test_rust_task_keeps_the_payload_record_and_the_launch(name):
    feature = construct_feature("rust", name)
    source = probes.build(feature, "rust").source
    assert "#[repr(C)]\npub struct Payload" in source
    assert "#[spirv(task_payload_workgroup_ext)] payload: &mut Payload" in source
    assert "emit_mesh_tasks_ext_payload(1, 1, 1, payload)" in source


@pytest.mark.parametrize("name", rustgpu.TASK_PROFILES)
def test_rust_task_emits_the_checked_record_and_profile_without_a_host(name):
    if not lowering.can_lower("rust"):
        pytest.skip("requires rust-gpu and spirv-dis")
    feature = construct_feature("rust", name)
    source = probes.build(feature, "rust").source
    text, reason = vulkan_draws._lower("rust", source, feature.target, "task")
    assert text, reason
    assert vulkan_task.entry(text, name) == "main"
    assert vulkan_draws._supported_module(text, feature.target, name)
    assert not vulkan_draws._supported_module(text, rustgpu.MESH_CORE, name)
    assert not vulkan_draws._supported_module(
        text + '\nOpExtension "SPV_KHR_ray_tracing_position_fetch"\n',
        feature.target,
        name,
    )


_ARRAY = _MODULE.replace(
    "%record = OpTypeStruct %uint",
    "%two = OpConstant %uint 2\n%array = OpTypeArray %uint %two\n%record = OpTypeStruct %array",
).replace(
    "OpAccessChain %scalar %payload %zero\nOpStore %leaf %one",
    "OpAccessChain %scalar %payload %zero %zero\nOpStore %leaf %one\n"
    "%other = OpAccessChain %scalar %payload %zero %one\nOpStore %other %two",
)


def test_array_output_is_a_single_record_with_two_unsigned_elements():
    assert vulkan_task.entry(_ARRAY, vulkan_task.ARRAY) == "start"
    for text in [
        _MODULE,
        _ARRAY.replace("OpTypeArray %uint %two", "OpTypeArray %uint %one"),
    ]:
        with pytest.raises(InterfaceChanged):
            vulkan_task.entry(text, vulkan_task.ARRAY)
    with pytest.raises(InterfaceChanged):
        vulkan_task.entry(_ARRAY, "task")


@pytest.mark.parametrize(
    "original,changed",
    [
        ("OpStore %other %two", ""),
        ("OpStore %leaf %one", ""),
        ("OpStore %other %two", "OpStore %leaf %two"),
        ("%payload %zero %one", "%payload %zero %two"),
        ("OpStore %other %two", "%v = OpLoad %uint %leaf\nOpStore %other %v"),
        ("OpStore %other %two", "%r = OpLoad %record %payload\nOpStore %payload %r"),
    ],
)
def test_task_array_needs_proof_for_each_slot(original, changed):
    assert original in _ARRAY
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_task.entry(_ARRAY.replace(original, changed), vulkan_task.ARRAY)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_array_mutations_do_not_mask_bad_or_partial_native_writes():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", vulkan_task.ARRAY), "glsl")
    assert row.outcome == "supported" and row.sources
    source, target = row.sources
    second = "payload.values[1] = 2u;"
    assert second in source and second in target
    wrong0 = target.replace("payload.values[0] = 1u;", "payload.values[0] = 2u;")
    wrong1 = target.replace(second, "payload.values[1] = 1u;")
    missing = target.replace(second, "")
    jobs = [
        row,
        *(
            replace(row, sources=pair)
            for pair in (
                (source, wrong0),
                (source, wrong1),
                (source.replace(second, "payload.values[1] = 1u;"), wrong1),
                (source, missing),
                (source.replace(second, ""), target),
            )
        ),
    ]
    (good, first, other, both, unsafe, incomplete), devices = execution.run(
        jobs, runtime.id, workers=1
    )
    assert devices == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for wrong in first, other:
        assert (
            wrong.outcome == "wrong"
            and execution.failure(wrong.detail) == execution.DIVERGED
        )
    assert not both.runtime and "native probe diverged" in both.unrun
    for unverified in unsafe, incomplete:
        assert not unverified.runtime and "straight-line" in unverified.unrun
