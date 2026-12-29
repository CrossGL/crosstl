"""Fragment draw coverage, device evidence and independent pixel checks."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    probes,
    runner,
    validators,
    vulkan_fragments,
)
from tools.coverage.model import Result

from .construct_grammar import construct_feature
from .execution_cases import SIN


def _row(name="fragment", language="glsl"):
    feature = construct_feature(language, name)
    return Result(feature, "input", "supported", sources=("native", "translated"))


@pytest.mark.parametrize("language", ["glsl", "hlsl", "slang", "spirv", "wgsl"])
@pytest.mark.parametrize(
    "name",
    [
        "fragment",
        "discard",
        "front-facing",
        "primitive-id",
        "fragment-coordinate",
        "multiple-render-targets",
        "flat-interpolation",
        "noperspective-interpolation",
    ],
)
def test_the_descriptor_free_fragment_templates_retain_both_sources(name, language):
    result = _row(name, language)
    assert runner._runs(result.feature, language)
    assert execution.executable(result)
    assert execution.executable(replace(result, direction="output"))


def test_a_name_alone_cannot_request_a_fragment_draw():
    row = _row()
    for changes in (
        dict(category="function"),
        dict(name="fragment-depth"),
        dict(signature=SIN.signature),
        dict(target="vulkan"),
        dict(extension="GL_EXT_nonuniform_qualifier"),
        dict(stage="vertex"),
        dict(language="metal"),
        dict(language="gles"),
    ):
        assert not vulkan_fragments.accepts(
            replace(row, feature=replace(row.feature, **changes))
        )
    assert not execution.executable(replace(row, reference="wgsl"))
    assert not execution.executable(replace(row, into="metal"))
    assert not execution.executable(replace(row, outcome="untested"))
    assert not execution.executable(replace(row, sources=()))


def test_a_draw_and_compute_cannot_stand_in_for_each_other():
    draw = _row()
    feature = replace(SIN, language="glsl")
    source = probes.build(feature, "glsl").source
    compute = Result(feature, "output", "supported", sources=(source, source))
    for first, second in ((compute, draw), (draw, compute)):
        assert execution.idle([first, replace(second, runtime="vulkan-lavapipe")]) == [
            "glsl"
        ]
    [unchosen], devices = execution.run([draw], "d3d12-warp")
    assert not devices and not unchosen.runtime
    assert unchosen.unrun == vulkan_fragments.NOT_SELECTED
    assert not execution.idle([unchosen])


_INTERFACE = """OpEntryPoint Fragment %1 "main" %2 %3
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
OpDecorate %3 Location 0
%4 = OpTypeFloat 32
%5 = OpTypeVector %4 2
%6 = OpTypeVector %4 4
%7 = OpTypePointer Input %5
%8 = OpTypePointer Output %6
%2 = OpVariable %7 Input
%3 = OpVariable %8 Output
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("Fragment", "Vertex"),
        ("OriginUpperLeft", "OriginLowerLeft"),
        ("OpDecorate %3 Location 0", "OpDecorate %3 Location 1"),
        ("OpTypeVector %4 2", "OpTypeVector %4 3"),
        ("OpTypeVector %4 4", "OpTypeVector %4 2"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpDecorate %2 Location 0", "OpDecorate %2 Location 0\nOpDecorate %2 Flat"),
        (
            "OpDecorate %3 Location 0",
            "OpDecorate %3 Location 0\nOpDecorate %9 Binding 1",
        ),
        (
            "OpVariable %8 Output",
            "OpVariable %8 Output\n%9 = OpVariable %10 PushConstant",
        ),
    ],
)
def test_fragment_abi_is_checked_before_pipeline_creation(before, after):
    assert vulkan_fragments.entry(_INTERFACE, "fragment") == "main"
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(_INTERFACE.replace(before, after), "fragment")


@pytest.mark.parametrize(
    "name, mode, other",
    [
        ("flat-interpolation", "Flat", "NoPerspective"),
        ("noperspective-interpolation", "NoPerspective", "Flat"),
    ],
)
def test_only_the_requested_interpolation_mode_on_the_uv_is_accepted(name, mode, other):
    marker = f"OpDecorate %2 {mode}\n"
    assert vulkan_fragments.entry(_INTERFACE + marker, name) == "main"
    for wrong in (
        "",
        marker * 2,
        marker.replace("%2", "%3"),
        marker.replace(mode, other),
        marker + f"OpDecorate %3 {other}\n",
        marker + "OpDecorate %2 Centroid\n",
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(_INTERFACE + wrong, name)


@pytest.mark.parametrize("signed", [0, 1])
def test_primitive_id_requires_a_flat_scalar_int32_input(signed):
    assembly = _INTERFACE.replace('"main" %2 %3', '"main" %2 %3 %9') + f"""
OpDecorate %9 BuiltIn PrimitiveId
OpDecorate %9 Flat
%10 = OpTypeInt 32 {signed}
%11 = OpTypePointer Input %10
%9 = OpVariable %11 Input
"""
    assert vulkan_fragments.entry(assembly, "primitive-id") == "main"
    for changed in (
        _INTERFACE,
        assembly.replace("OpTypeInt 32", "OpTypeInt 16"),
        assembly.replace("OpTypeInt 32", "OpTypeInt 64"),
        assembly.replace("PrimitiveId", "SampleId"),
        assembly.replace("OpDecorate %9 Flat", ""),
        assembly.replace("OpVariable %11 Input", "OpVariable %11 Output"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(changed, "primitive-id")
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(assembly, "fragment")


@pytest.mark.parametrize("length", [None, 255, 257, 512])
def test_missing_or_malformed_pixels_cannot_be_comparisons(tmp_path, length):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    if length is not None:
        (tmp_path / "pixels.bin").write_bytes(bytes(length))
    outputs = {}
    evidence = vulkan_fragments._readback(
        tmp_path / "execute.json", record, "00000-native", outputs, "fragment", runtime
    )
    assert evidence["outcome"] == "harness-error"
    assert not outputs


@pytest.mark.parametrize(
    "failure", ["timeout", "runtime-error", "driver-rejected", "unavailable"]
)
def test_no_reference_means_no_comparison(monkeypatch, failure):
    def rejected(items, selection, root):
        record = {
            "outcome": failure,
            "runtime": "vulkan-lavapipe",
            "execution": {"status": failure},
        }
        return {0: (record, record, {})}, "vulkan-lavapipe", {}

    monkeypatch.setattr(vulkan_fragments, "run", rejected)
    [row], _ = execution.run([_row()], "vulkan-lavapipe")
    assert row.outcome == "supported" and not row.runtime
    assert f"its native probe did not run ({failure})" in row.unrun
    assert execution.idle([row]) == ["glsl"]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_lavapipe_detects_one_wrong_pixel_wrong_facing_and_changed_bindings():
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    rows = [
        runner.run_output(construct_feature("glsl", name), "glsl")
        for name in vulkan_fragments.PROBES
    ]
    assert all(r.sources and r.outcome == "supported" for r in rows)
    front = next(r for r in rows if r.feature.name == "front-facing")
    native, translated = front.sources
    wrong = translated.replace("gl_FrontFacing", "!gl_FrontFacing")
    reversed_winding = replace(front, sources=(native, wrong))
    both_wrong = replace(
        front, sources=(native.replace("gl_FrontFacing", "!gl_FrontFacing"), wrong)
    )
    mrt = next(r for r in rows if r.feature.name == "multiple-render-targets")
    native, translated = mrt.sources
    pixel = translated.replace(
        "return;", "if (uv.x > 0.8 && uv.y > 0.8) extra.w = 0.0; return;"
    )
    moved = translated.replace("layout(location = 1) out", "layout(location = 3) out")
    changed = [replace(mrt, sources=(native, s)) for s in (pixel, moved)]
    checked, devices = execution.run(
        [*rows, reversed_winding, both_wrong, *changed], "vulkan-lavapipe", workers=1
    )
    assert devices == ["vulkan-lavapipe"]
    assert all(
        r.runtime == devices[0] and r.outcome == "supported" for r in checked[:-4]
    )
    facing, untrusted, last, layout = checked[-4:]
    assert execution.failure(facing.detail) == execution.DIVERGED
    assert not untrusted.runtime and "its native probe diverged" in untrusted.unrun
    assert "color 0 pixel (0, 0)" in untrusted.unrun
    assert execution.failure(last.detail) == execution.DIVERGED
    assert "1 output words differ. The first, word 127" in last.detail
    assert execution.failure(layout.detail) == execution.REBOUND
    for failure in (facing, last, layout):
        assert failure.outcome == "wrong" and failure.runtime == devices[0]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("mode", ["flat", "noperspective"])
def test_interpolation_requires_both_the_qualifier_and_the_pixel_values(mode):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", mode + "-interpolation"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def smooth(source):
        changed = source.replace(mode + " in vec2", "in vec2")
        assert changed != source
        return changed

    def tinted(source):
        changed = source.replace("vec4(uv, 0.0,", "vec4(uv, 1.0,")
        assert changed != source
        return changed

    controls = [
        (native, smooth(translated)),
        (smooth(native), translated),
        (native, tinted(translated)),
        (tinted(native), tinted(translated)),
    ]
    checked, devices = execution.run(
        [replace(row, sources=values) for values in controls],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    lost, no_reference, wrong, both_wrong = checked
    assert (
        lost.outcome == "wrong" and execution.failure(lost.detail) == execution.REBOUND
    )
    assert "interpolation" in lost.detail
    assert not no_reference.runtime and "interface-changed" in no_reference.unrun
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert "16 output words differ" in wrong.detail
    assert not both_wrong.runtime and "native probe diverged" in both_wrong.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_primitive_id_observes_all_four_generated_triangles():
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", "primitive-id"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def masked(source):
        # Keep the BuiltIn, but every ID in this four-triangle draw becomes zero.
        assert "gl_PrimitiveID" in source
        return source.replace("gl_PrimitiveID", "(gl_PrimitiveID & 4)")

    controls = [
        (native, masked(translated)),
        (masked(native), masked(translated)),
        (native, translated.replace("gl_PrimitiveID", "0")),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, masked_only, both, removed = checked
    assert good.outcome == "supported" and good.runtime == devices[0]
    assert masked_only.outcome == "wrong"
    assert execution.failure(masked_only.detail) == execution.DIVERGED
    assert "12 output words differ. The first, word 10" in masked_only.detail
    assert not both.runtime and "color 0 pixel (2, 0) component 2" in both.unrun
    assert (
        removed.outcome == "wrong"
        and execution.failure(removed.detail) == execution.REBOUND
    )
