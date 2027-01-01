"""Single-writer control point checks on the original Vulkan modules."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    rustgpu,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature

CONTROL = "tessellation-control"


@pytest.mark.parametrize("name", vulkan_control.GLSL_PROBES)
@pytest.mark.parametrize("language", ["glsl", "spirv"])
def test_control_routes_are_distinct_from_evaluation(language, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    for change in (
        dict(stage="tessellation-evaluation"),
        dict(stage="compute"),
        dict(category="operator"),
        dict(language="gles"),
        dict(target="vulkan"),
    ):
        assert not vulkan_draws.supports(replace(feature, **change))
    pair = replace(row, direction=PAIR, into="glsl" if language == "spirv" else "spirv")
    assert vulkan_draws.accepts(pair)
    for target in ("gles", "slang", "hlsl", "wgsl", "rust"):
        assert not vulkan_draws.accepts(replace(pair, into=target))


_MODULE = """OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationControl %main "control" %id %input %position %outer %inner
OpExecutionMode %main OutputVertices 3
OpDecorate %id BuiltIn InvocationId
OpDecorate %input Location 0
OpDecorate %position Location 0
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %outer Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %inner Patch
%void = OpTypeVoid
%fn = OpTypeFunction %void
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%bool = OpTypeBool
%zero = OpConstant %int 0
%one = OpConstant %int 1
%two = OpConstant %int 2
%three = OpConstant %int 3
%four = OpConstant %int 4
%max = OpConstant %int 32
%level = OpConstant %float 1
%vec4 = OpTypeVector %float 4
%in = OpTypeArray %vec4 %max
%out = OpTypeArray %vec4 %three
%edges = OpTypeArray %float %four
%inside = OpTypeArray %float %two
%a = OpTypePointer Input %int
%b = OpTypePointer Input %in
%c = OpTypePointer Output %out
%d = OpTypePointer Output %edges
%e = OpTypePointer Output %inside
%f = OpTypePointer Input %vec4
%g = OpTypePointer Output %vec4
%h = OpTypePointer Output %float
%id = OpVariable %a Input
%input = OpVariable %b Input
%position = OpVariable %c Output
%outer = OpVariable %d Output
%inner = OpVariable %e Output
%main = OpFunction %void None %fn
%entry = OpLabel
%lane = OpLoad %int %id
%corner = OpAccessChain %f %input %lane
%value = OpLoad %vec4 %corner
%slot = OpAccessChain %g %position %lane
OpStore %slot %value
%owner = OpIEqual %bool %lane %zero
OpSelectionMerge %end None
OpBranchConditional %owner %write %end
%write = OpLabel
%p = OpAccessChain %h %outer %zero
%q = OpAccessChain %h %outer %one
%r = OpAccessChain %h %outer %two
%s = OpAccessChain %h %inner %zero
OpStore %p %level
OpStore %q %level
OpStore %r %level
OpStore %s %level
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("OutputVertices 3", "OutputVertices 4"),
        ("OpDecorate %outer Patch", ""),
        ("Location 0", "Location 1"),
        ("OpTypeInt 32", "OpTypeInt 16"),
        ("OpTypeArray %vec4 %three", "OpTypeArray %vec4 %four"),
    ],
)
def test_require_the_triangle_control_interface(before, after):
    assert vulkan_control.entry(_MODULE, CONTROL, "glsl") == "control"
    with pytest.raises(InterfaceChanged):
        vulkan_control.entry(_MODULE.replace(before, after), CONTROL, "glsl")


@pytest.mark.parametrize(
    "before,after",
    [
        ("%lane %zero", "%zero %zero"),
        ("%owner %write %end", "%owner %end %write"),
        ("%position %lane", "%position %zero"),
        ("%input %lane", "%input %three"),
        ("%input %lane", "%input %unknown"),
        ("OpLoad %vec4 %corner", "OpLoad %in %input"),
        ("OpStore %q %level", ""),
        ("OpStore %q %level", "OpStore %p %level"),
        ("OpConstant %float 1", "OpConstant %float 32"),
        ("OpBranch %end", "OpBranch %write"),
        ("OpLoad %vec4 %corner", "OpFunctionCall %vec4 %other"),
        ("OpReturn", "OpControlBarrier %one %one %one\nOpReturn"),
    ],
)
def test_never_submit_unproven_access_or_patch_ownership(before, after):
    assert before in _MODULE
    with pytest.raises(IndirectOutput):
        vulkan_control.entry(_MODULE.replace(before, after), CONTROL, "glsl")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name,before,after",
    [
        (CONTROL, "Outer[2] = 1.0", "Outer[2] = 0.5"),
        (vulkan_control.VERTICES, "Inner[0] = 1.0", "Inner[0] = 0.5"),
        (vulkan_control.EXTRA, "extra = position[0]", "extra = position[2]"),
    ],
)
def test_native_patch_values_are_the_first_gate(name, before, after):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_input(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, target = row.sources
    assert before in source and before in target
    wrong = target.replace(before, after)
    # Duplicating a writer must prevent dispatch even if the values happen to agree.
    unsafe = target.replace(
        "gl_InvocationID == 0", "gl_InvocationID == gl_InvocationID"
    )
    assert unsafe != target
    cases = [(source, wrong), (source.replace(before, after), wrong), (source, unsafe)]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in cases)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, bad, both, refused = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        bad.outcome == "wrong" and execution.failure(bad.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not refused.runtime and "single-owner" in refused.unrun


@pytest.mark.parametrize("name", [CONTROL, vulkan_control.VERTICES])
def test_control_profiles_match_the_stage_and_direction(name, tmp_path):
    feature = construct_feature("rust", name)
    assert feature.target == rustgpu.CONTROL_CORE
    row = Result(feature, "input", "supported", sources=("native", "generated"))
    assert vulkan_draws.accepts(row)
    pair = replace(
        row,
        feature=construct_feature("spirv", name),
        direction=PAIR,
        into="rust",
        partner_target=rustgpu.CONTROL_CORE,
    )
    assert vulkan_draws.accepts(pair)
    for profile in ("", rustgpu.EVALUATION_CORE, rustgpu.GEOMETRY_CORE):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, target=profile))
        )
        assert not vulkan_draws.accepts(replace(pair, partner_target=profile))
        module, result = vulkan_draws._module(tmp_path, "rust", "", name, 0, profile)
        assert module is None and result["outcome"] == "unavailable"


def test_missing_control_profile_cannot_use_a_default_binary(monkeypatch):
    from types import SimpleNamespace

    from tests.conformance import runner as conformance

    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    monkeypatch.setattr(
        conformance,
        "select_runtimes",
        lambda *_: {"spirv": [(runtime, SimpleNamespace(available=True))]},
    )
    monkeypatch.setattr(vulkan_draws, "_fixture", lambda path, _: (path, ""))
    monkeypatch.setattr(lowering, "can_lower", lambda _: False)
    monkeypatch.setattr(
        runtimes, "execute", lambda *_: pytest.fail("missing compiler submitted a draw")
    )
    row = Result(
        construct_feature("rust", CONTROL),
        "input",
        "supported",
        sources=("native", "generated"),
    )
    [checked], _ = execution.run([row], runtime.id, workers=1)
    assert checked.outcome == "supported" and not checked.runtime
    assert "rust compiler or spirv-dis is unavailable" in checked.unrun


def _rust_copy(count):
    # A by-value Rust input goes through a function-local copy. Its access
    # chains select an invocation and can additionally select a component.
    return (
        _MODULE.replace("OpTypeArray %vec4 %max", f"OpTypeArray %vec4 {count}")
        .replace(
            "%a = OpTypePointer",
            "%tmp = OpTypePointer Function %in\n%a = OpTypePointer",
        )
        .replace("OpTypePointer Input %vec4", "OpTypePointer Function %vec4")
        .replace(
            "%lane = OpLoad",
            """%local = OpVariable %tmp Function
OpSelectionMerge %scope_end None
OpSwitch %zero %next
%next = OpLabel
%array = OpLoad %in %input
OpStore %local %array
%lane = OpLoad""",
        )
        .replace(
            "OpAccessChain %f %input %lane", "OpInBoundsAccessChain %f %local %lane"
        )
        .replace("OpReturn", "OpBranch %scope_end\n%scope_end = OpLabel\nOpReturn")
    )


def test_control_copy_requires_exactly_three_supplied_points():
    copied = _rust_copy("%three")
    assert vulkan_control.entry(copied, CONTROL, "rust") == "control"
    for broken in (
        _rust_copy("%max"),
        copied.replace("%local %lane", "%local %three"),
        copied.replace("%local %lane", "%local %lane %four"),
        copied.replace("OpStore %local %array", ""),
        copied.replace(
            "OpStore %local %array", "OpStore %local %array\nOpStore %local %array"
        ),
        copied.replace("OpSwitch %zero %next", "OpSwitch %zero %next 1 %end"),
    ):
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(broken, CONTROL, "rust")


@pytest.mark.parametrize("source", ["glsl", "spirv"])
@pytest.mark.parametrize("name", [CONTROL, vulkan_control.VERTICES])
def test_full_patch_is_specific_to_rust_pairs(source, name):
    row = Result(
        construct_feature(source, name),
        PAIR,
        "supported",
        sources=("native", "generated"),
        into="rust",
        partner_target=rustgpu.CONTROL_CORE,
    )
    assert vulkan_draws.accepts(row)
    assert vulkan_control.input_points(row) == 32
    for other in (
        replace(row, into="glsl", partner_target=""),
        replace(row, partner_target=""),
        replace(
            row, feature=construct_feature("rust", name), into="", direction="output"
        ),
    ):
        assert vulkan_control.input_points(other) == 3


def test_both_halves_must_declare_a_full_patch_before_wide_reads():
    upper = _MODULE.replace("%max =", "%last = OpConstant %int 31\n%max =").replace(
        "%input %lane", "%input %last"
    )
    copied = _rust_copy("%max")
    for assembly, language in ((upper, "glsl"), (copied, "rust")):
        assert (
            vulkan_control.entry(assembly, CONTROL, language, supplied=32) == "control"
        )
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(assembly, CONTROL, language)
    with pytest.raises(InterfaceChanged):
        vulkan_control.entry(_rust_copy("%three"), CONTROL, "rust", supplied=32)
    with pytest.raises(IndirectOutput):
        vulkan_control.entry(
            upper.replace("%input %last", "%input %max"), CONTROL, "spirv", supplied=32
        )
    with pytest.raises(IndirectOutput):
        vulkan_control.entry(
            copied.replace("%position %lane", "%position %three"),
            CONTROL,
            "rust",
            supplied=32,
        )


def test_typed_rust_hull_needs_a_matching_copy_before_the_barrier():
    def shader(size):
        return (
            _rust_copy(size)
            .replace(
                "OpExecutionMode %main OutputVertices 3",
                """OpExecutionMode %main OutputVertices 3
OpExecutionMode %main Triangles
OpExecutionMode %main SpacingEqual
OpExecutionMode %main VertexOrderCw""",
            )
            .replace(
                "OpStore %slot %value",
                "OpStore %slot %value\nOpControlBarrier %two %four %zero",
            )
        )

    three = shader("%three")
    assert vulkan_control.entry(three, CONTROL, "rust", hull=True) == "control"
    for invalid in (
        shader("%max"),
        three.replace("%lane %zero", "%zero %zero"),
        three.replace("%array = OpLoad", "%other = OpLoad %in %input\n%array = OpLoad"),
        three.replace("OpControlBarrier %two %four %zero", ""),
    ):
        assert invalid != three
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(invalid, CONTROL, "rust", hull=True)


def _indexed_points():
    return (
        _MODULE.replace(
            "%id = OpVariable",
            "%tmp = OpTypePointer Function %out\n%item = OpTypePointer Function %vec4\n%id = OpVariable",
        )
        .replace(
            "%lane = OpLoad",
            """%local = OpVariable %tmp Function
%first = OpAccessChain %f %input %zero
%v0 = OpLoad %vec4 %first
%second = OpAccessChain %f %input %one
%v1 = OpLoad %vec4 %second
%third = OpAccessChain %f %input %two
%v2 = OpLoad %vec4 %third
%p0 = OpInBoundsAccessChain %item %local %zero
OpStore %p0 %v0
%p1 = OpInBoundsAccessChain %item %local %one
OpStore %p1 %v1
%p2 = OpInBoundsAccessChain %item %local %two
OpStore %p2 %v2
%lane = OpLoad""",
        )
        .replace(
            "OpAccessChain %f %input %lane",
            "OpInBoundsAccessChain %item %local %lane",
        )
    )


@pytest.mark.parametrize("supplied", [3, 32])
def test_local_point_copy_checks_source_extent_and_lane_ownership(supplied):
    module = _indexed_points()
    check = vulkan_control.entry
    assert check(module, CONTROL, "rust", supplied=supplied) == "control"
    with pytest.raises(IndirectOutput):
        check(module, CONTROL, "glsl", supplied=supplied)
    for before, after in (
        ("Function %out", "Function %in"),
        ("%input %two", "%input %three"),
        ("%local %two", "%local %three"),
        ("%local %lane", "%local %three"),
        ("%local %lane", "%local %zero"),
        ("OpStore %p1 %v1", ""),
        ("OpStore %p2 %v2", "OpStore %p2 %v1"),
        ("OpStore %p2 %v2", "OpStore %p2 %v2\nOpStore %p2 %v2"),
        ("OpStore %p2 %v2", "%early = OpLoad %vec4 %p0\nOpStore %p2 %v2"),
        ("%position %lane", "%position %zero"),
    ):
        assert before in module
        with pytest.raises(IndirectOutput):
            check(module.replace(before, after), CONTROL, "rust", supplied=supplied)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_rust_counts_the_original_three_point_patch():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, GLSL and SPIR-V tools")
    feature = construct_feature("rust", vulkan_control.VERTICES)
    row = runner.run_output(feature, "rust")
    assert row.outcome == "supported" and row.sources
    assert vulkan_control.input_points(row) == 3
    source, target = row.sources
    prefix = "[inPosition[0], inPosition[1], inPosition[2]]"
    assert prefix in target and "inPosition: [Vec4; 32]" in target
    wide = target.replace(prefix, "inPosition")
    wrong = target.replace(
        "(gl_PatchVerticesIn as f32)", "(gl_PatchVerticesIn as f32 * 2.0)"
    )
    assert wrong != target
    checked, devices = execution.run(
        [
            row,
            replace(row, sources=(source, wrong)),
            replace(row, sources=(source, wide)),
        ],
        runtime.id,
        workers=1,
    )
    assert devices == [runtime.id]
    good, damaged, overread = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert damaged.outcome == "wrong"
    assert execution.failure(damaged.detail) == execution.DIVERGED
    assert not overread.runtime and "single-owner" in overread.unrun
