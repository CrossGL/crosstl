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
        "fragment-depth",
        "multiple-render-targets",
        "flat-interpolation",
        "noperspective-interpolation",
        "sample-interpolation",
        "centroid-interpolation",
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
        dict(name="sample-mask"),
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


def test_conservative_depth_has_no_native_wgsl_template():
    draw = _row("conservative-depth")
    assert execution.executable(draw)
    assert not vulkan_fragments.accepts(
        replace(draw, feature=replace(draw.feature, language="wgsl"))
    )
    assert not vulkan_fragments.accepts(replace(draw, direction="pair", into="wgsl"))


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
        ("sample-interpolation", "Sample", "Flat"),
        ("centroid-interpolation", "Centroid", "Sample"),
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
@pytest.mark.parametrize(
    "name, builtin",
    [
        ("primitive-id", "PrimitiveId"),
        ("layer", "Layer"),
        ("viewport-index", "ViewportIndex"),
    ],
)
def test_fragment_indices_require_a_flat_scalar_int32_input(signed, name, builtin):
    assembly = _INTERFACE.replace('"main" %2 %3', '"main" %2 %3 %9') + f"""
OpDecorate %9 BuiltIn {builtin}
OpDecorate %9 Flat
%10 = OpTypeInt 32 {signed}
%11 = OpTypePointer Input %10
%9 = OpVariable %11 Input
"""
    assert vulkan_fragments.entry(assembly, name) == "main"
    for changed in (
        _INTERFACE,
        assembly.replace("OpTypeInt 32", "OpTypeInt 16"),
        assembly.replace("OpTypeInt 32", "OpTypeInt 64"),
        assembly.replace(builtin, "SampleId"),
        assembly.replace("OpDecorate %9 Flat", ""),
        assembly.replace("OpVariable %11 Input", "OpVariable %11 Output"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(changed, name)
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(assembly, "fragment")


def test_fragment_depth_requires_the_output_and_the_replacing_mode():
    mode = "OpExecutionMode %1 DepthReplacing"
    assembly = _INTERFACE.replace('"main" %2 %3', '"main" %2 %3 %9') + f"""
{mode}
OpDecorate %9 BuiltIn FragDepth
%10 = OpTypePointer Output %4
%9 = OpVariable %10 Output
"""
    assert vulkan_fragments.entry(assembly, "fragment-depth") == "main"
    greater = assembly + "OpExecutionMode %1 DepthGreater\n"
    assert vulkan_fragments.entry(greater, "conservative-depth") == "main"
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(greater, "fragment-depth")
    for changed in (
        assembly,
        greater.replace("DepthGreater", "DepthLess"),
        greater.replace(mode, ""),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(changed, "conservative-depth")
    for changed in (
        _INTERFACE + mode,
        assembly.replace(mode, ""),
        assembly.replace("DepthReplacing", "EarlyFragmentTests"),
        assembly.replace("FragDepth", "FragCoord"),
        assembly.replace("Output %4", "Output %6"),
        assembly.replace("%9 = OpVariable %10 Output", "%9 = OpVariable %10 Input"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(changed, "fragment-depth")
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(assembly, "fragment")


@pytest.mark.parametrize(
    "name, length",
    [
        ("fragment", None),
        ("fragment", 255),
        ("fragment", 257),
        ("fragment", 512),
        ("fragment-depth", 256),
        ("fragment-depth", 319),
        ("fragment-depth", 321),
    ],
)
def test_missing_or_malformed_pixels_cannot_be_comparisons(tmp_path, name, length):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    if length is not None:
        (tmp_path / "pixels.bin").write_bytes(bytes(length))
    outputs = {}
    evidence = vulkan_fragments._readback(
        tmp_path / "execute.json", record, "00000-native", outputs, name, runtime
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


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("name", ["fragment-depth", "conservative-depth"])
def test_one_ulp_in_the_last_depth_pixel_cannot_hide_behind_matching_color(name):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def perturb(source):
        # The bottom right value is exactly 0.6875 (0x3f300000).
        assert "gl_FragDepth =" in source
        return source.replace(
            "gl_FragDepth =",
            "gl_FragDepth = (uv.x > 0.8 && uv.y > 0.8) ? uintBitsToFloat(0x3f300001u) :",
        )

    def omit(source):
        if name == "conservative-depth":
            # Retain a complete depth write while dropping its promised direction.
            assert "depth_greater" in source
            return source.replace("depth_greater", "depth_any")
        return source.replace("gl_FragDepth =", "float unusedDepth =")

    controls = [
        (native, perturb(translated)),
        (perturb(native), perturb(translated)),
        (native, omit(translated)),
        (omit(native), translated),
        (native, translated.replace("vec4(uv, 0.0,", "vec4(uv, 1.0,")),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, depth, both, dropped, no_reference, color = checked
    assert good.outcome == "supported" and good.runtime == devices[0]
    assert (
        depth.outcome == "wrong"
        and execution.failure(depth.detail) == execution.DIVERGED
    )
    assert "1 output words differ. The first, word 79" in depth.detail
    assert not both.runtime and "depth pixel (3, 3)" in both.unrun
    assert (
        dropped.outcome == "wrong"
        and execution.failure(dropped.detail) == execution.REBOUND
    )
    assert not no_reference.runtime and "interface-changed" in no_reference.unrun
    assert color.outcome == "wrong" and "16 output words differ" in color.detail


@pytest.mark.parametrize("language", ["glsl", "slang", "spirv", "rust"])
def test_points_need_a_native_fragment_input_in_each_language(language):
    draw = _row("point-coordinate", language)
    assert execution.executable(draw)
    assert execution.executable(replace(draw, direction="output"))
    for missing in ("hlsl", "wgsl", "hlsl-vulkan"):
        assert not vulkan_fragments.accepts(
            replace(draw, feature=replace(draw.feature, language=missing, target=""))
        )
        assert not vulkan_fragments.accepts(
            replace(draw, direction="pair", into=missing)
        )


def test_point_coordinate_requires_an_independent_vec2_builtin():
    assembly = _INTERFACE.replace('"main" %2 %3', '"main" %2 %3 %9') + """
OpDecorate %9 BuiltIn PointCoord
%9 = OpVariable %7 Input
"""
    assert vulkan_fragments.entry(assembly, "point-coordinate") == "main"
    for wrong in (
        _INTERFACE,
        assembly.replace("PointCoord", "FragCoord"),
        assembly.replace("BuiltIn PointCoord", "Location 1"),
        assembly.replace("%2 %3 %9", "%2 %3"),
        assembly + "OpDecorate %9 Flat\n",
        assembly.replace("%9 = OpVariable %7", "%9 = OpVariable %10")
        + "%10 = OpTypePointer Input %6\n",
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(wrong, "point-coordinate")
    with pytest.raises(InterfaceChanged):
        vulkan_fragments.entry(assembly, "fragment")


@pytest.mark.parametrize(
    "parameters",
    [
        "float2 uv : TEXCOORD0, float2 p : TEXCOORD1",
        "float2 uv : TEXCOORD0, float2 p : SV_PointCoord, float2 q : SV_PointCoord",
        "float2 uv : TEXCOORD1, float2 p : SV_PointCoord",
        "float2 uv : TEXCOORD0 /* float2 p : SV_PointCoord */",
    ],
)
def test_slang_point_and_uv_semantics_are_checked_separately(tmp_path, parameters):
    source = f"float4 main({parameters}) : SV_Target {{return 1.0;}}"
    module, evidence = vulkan_fragments._module(
        tmp_path / "bad", "slang", source, "point-coordinate", 0, ""
    )
    assert module is None and evidence["outcome"] == "interface-changed"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_lavapipe_points_use_both_generated_coordinates_and_the_uv_varying():
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", "point-coordinate"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def shifted(source, replacement):
        assert "gl_PointCoord" in source
        return source.replace("gl_PointCoord", replacement)

    swapped = shifted(translated, "gl_PointCoord.yx")
    controls = [
        (native, swapped),
        (shifted(native, "gl_PointCoord.yx"), swapped),
        (native, translated.replace("uv.x", "uv.y")),
        (native, shifted(translated, "vec2(0.5)")),
        (shifted(native, "vec2(0.5)"), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, axes, both, varying, removed, untrusted = checked
    assert good.outcome == "supported" and good.runtime == devices[0]
    for wrong in (axes, varying, removed):
        assert wrong.outcome == "wrong" and wrong.runtime == devices[0]
    assert execution.failure(axes.detail) == execution.DIVERGED
    assert "24 output words differ. The first, word 4" in axes.detail
    assert not both.runtime and "color 0 pixel (1, 0) component 0" in both.unrun
    assert execution.failure(varying.detail) == execution.DIVERGED
    assert "16 output words differ. The first, word 2" in varying.detail
    assert execution.failure(removed.detail) == execution.REBOUND
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.parametrize("name", ["sample-index", "sample-mask-input", "sample-mask"])
@pytest.mark.parametrize("signed", [0, 1])
def test_fragment_sample_interfaces_have_exact_width_direction_and_interpolation(
    name, signed
):
    storage = "Output" if name == "sample-mask" else "Input"
    index = name == "sample-index"
    builtin = "SampleId" if index else "SampleMask"
    element = "%10" if index else "%12"
    assembly = _INTERFACE.replace('"main" %2 %3', '"main" %2 %3 %9') + f"""
OpDecorate %9 BuiltIn {builtin}
%10 = OpTypeInt 32 {signed}
%11 = OpConstant %10 1
%12 = OpTypeArray %10 %11
%13 = OpTypePointer {storage} {element}
%9 = OpVariable %13 {storage}
"""
    flat = "OpDecorate %9 Flat\n"
    if storage == "Input":
        assembly += flat
    assert vulkan_fragments.entry(assembly, name) == "main"
    for changed in (
        _INTERFACE,
        assembly.replace("OpTypeInt 32", "OpTypeInt 16"),
        assembly.replace("OpTypeInt 32", "OpTypeInt 64"),
        assembly.replace("OpVariable %13 " + storage, "OpVariable %13 Private"),
        assembly.replace(" %9 BuiltIn " + builtin, " %9 BuiltIn PrimitiveId"),
        assembly.replace(flat, "") if flat in assembly else assembly + flat,
        assembly.replace(
            f"OpTypePointer {storage} {element}",
            f"OpTypePointer {storage} " + ("%12" if index else "%10"),
        ),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(changed, name)
    if not index:
        for changed in (
            assembly.replace("OpConstant", "OpSpecConstant"),
            assembly.replace("OpConstant %10 1", "OpConstant %10 2"),
            assembly.replace("OpTypeArray %10", "OpTypeArray %4"),
        ):
            with pytest.raises(InterfaceChanged):
                vulkan_fragments.entry(changed, name)
        other = "sample-mask" if name == "sample-mask-input" else "sample-mask-input"
        with pytest.raises(InterfaceChanged):
            vulkan_fragments.entry(assembly, other)
