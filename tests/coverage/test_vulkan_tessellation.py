"""Exercise the observable triangle, quad and isoline evaluation probes."""

import os
from dataclasses import replace

import numpy as np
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
    vulkan_control,
    vulkan_draws,
)
from tools.coverage import vulkan_tessellation as evaluation
from tools.coverage import vulkan_vertices
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize(
    "language,name",
    [
        (lang, name)
        for lang in ("glsl", "hlsl", "rust", "slang", "spirv")
        for name in evaluation.PROBES
        if not (
            name in ("tessellation-winding-cw", evaluation.POINTS)
            and lang in ("hlsl", "slang")
        )
    ],
)
def test_only_evaluation_templates_with_known_patch_layouts(language, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert feature.target == (rustgpu.EVALUATION_CORE if language == "rust" else "")
    for change in (
        dict(stage="tessellation-control"),
        dict(category="compute"),
        dict(target="vulkan"),
        dict(language="wgsl"),
        dict(name="tessellation-patch-input"),
        dict(name="tessellation-spacing-fractional-odd"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    partner = "rust" if language != "rust" else "spirv"
    profile = rustgpu.EVALUATION_CORE if partner == "rust" else ""
    pair = replace(row, direction=PAIR, into=partner, partner_target=profile)
    assert vulkan_draws.accepts(pair)
    assert not vulkan_draws.accepts(replace(pair, partner_target=rustgpu.GEOMETRY_CORE))
    if name in ("tessellation-winding-cw", evaluation.POINTS):
        for target in ("hlsl", "slang"):
            assert not vulkan_draws.accepts(
                replace(pair, into=target, partner_target="")
            )


_MODULE = """OpCapability Tessellation
OpEntryPoint TessellationEvaluation %entry "evaluate" %corners %coord %outer %inner %position
OpExecutionMode %entry Triangles
OpExecutionMode %entry VertexOrderCcw
OpExecutionMode %entry SpacingEqual
OpDecorate %corners Location 0
OpDecorate %coord BuiltIn TessCoord
OpDecorate %outer Patch
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %inner Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %position BuiltIn Position
%float = OpTypeFloat 32
%vec4 = OpTypeVector %float 4
%vec3 = OpTypeVector %float 3
%int = OpTypeInt 32 0
%size = OpConstant %int 32
%two = OpConstant %int 2
%four = OpConstant %int 4
%points = OpTypeArray %vec4 %size
%edges = OpTypeArray %float %four
%inside = OpTypeArray %float %two
%a = OpTypePointer Input %points
%b = OpTypePointer Input %vec3
%c = OpTypePointer Input %edges
%d = OpTypePointer Input %inside
%e = OpTypePointer Output %vec4
%f = OpTypePointer Input %vec4
%corners = OpVariable %a Input
%coord = OpVariable %b Input
%outer = OpVariable %c Input
%inner = OpVariable %d Input
%position = OpVariable %e Output
%entry = OpFunction %void None %signature
%body = OpLabel
%ptr = OpAccessChain %f %corners %two
%value = OpLoad %vec4 %ptr
OpStore %position %value
OpReturn
OpFunctionEnd
"""
_NAME = "tessellation-level-input"


@pytest.mark.parametrize(
    "before, after",
    [
        ("TessellationEvaluation", "TessellationControl"),
        ("Triangles", "Quads"),
        ("SpacingEqual", "SpacingFractionalOdd"),
        ("VertexOrderCcw", "VertexOrderCw"),
        ("Location 0", "Location 1"),
        ("BuiltIn Position", "BuiltIn PointSize"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpConstant %int 32", "OpConstant %int 2"),
        ("OpTypeVector %float 3", "OpTypeVector %float 2"),
        ("OpDecorate %outer Patch", ""),
        ("OpDecorate %inner Patch", "OpDecorate %coord Patch"),
        ("OpDecorate %inner Patch", "OpDecorate %inner Patch\nOpDecorate %inner Patch"),
        ("OpTypeArray %float %four", "OpTypeArray %float %two"),
        ("BuiltIn TessLevelInner", "BuiltIn TessLevelOuter"),
        ("OpStore %position %value", ""),
    ],
)
def test_patch_decorations_input_widths_and_triangle_modes_are_required(before, after):
    assert evaluation.entry(_MODULE, _NAME, "glsl") == ("evaluate", 0)
    with pytest.raises(InterfaceChanged):
        evaluation.entry(_MODULE.replace(before, after), _NAME, "glsl")


@pytest.mark.parametrize(
    "change",
    [
        "OpLoad %points %corners",
        "OpAccessChain %f %corners %four",
        "OpAccessChain %f %corners %value",
        "OpCopyObject %a %corners",
    ],
)
def test_never_submit_unproven_control_point_reads(change):
    with pytest.raises(vulkan_vertices.IndirectOutput):
        evaluation.entry(
            _MODULE.replace("OpAccessChain %f %corners %two", change), _NAME, "glsl"
        )


def test_a_retained_hull_stage_does_not_replace_the_selected_entry():
    control = """OpEntryPoint TessellationControl %hull "control" %in
OpExecutionMode %hull OutputVertices 3
OpDecorate %in Location 0
%in = OpVariable %a Input
"""
    assert evaluation.entry(control + _MODULE, _NAME, "spirv") == ("evaluate", 0)
    with pytest.raises(vulkan_vertices.IndirectOutput):
        evaluation.entry(control.replace("%in", "%corners") + _MODULE, _NAME, "spirv")
    with pytest.raises(InterfaceChanged):
        evaluation.entry(
            control + _MODULE.replace("Triangles", "Isolines"), _NAME, "spirv"
        )


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize(
    "source",
    [
        "float4 corner: POSITION1;",
        'float4 corner: POSITION; [partitioning("fractional_even")]',
        'float4 corner: POSITION; [outputtopology("triangle_cw")]',
    ],
)
def test_directx_cannot_renumber_the_only_input_or_override_the_hull(
    tmp_path, language, source
):
    module, result = vulkan_draws._module(
        tmp_path, language, source, _NAME, 0, "", language
    )
    assert module is None and result["outcome"] == "interface-changed"


def test_isoline_companion_checks_both_references_and_keeps_every_word():
    keys = ("00003-native", "00003-translated")
    for side in keys:
        companion = "visible-" + side
        for status in (None, "diverged", "timeout", "unavailable", "preserved"):
            records = {}
            outputs = {}
            for key in keys:
                for label, first in ((key, 0), ("visible-" + key, 64)):
                    records[label] = {"outcome": "preserved"}
                    outputs[label] = np.arange(first, first + 64, dtype=np.uint32)
            if status is None:
                del records[companion]
            else:
                records[companion] = {"outcome": status}
            vulkan_draws._join_control(3, records, outputs, "single-line patch")
            for key in keys:
                expected = status or "unavailable" if key == side else "preserved"
                assert records[key]["outcome"] == expected
                total = 128 if expected == "preserved" else 64
                assert np.array_equal(outputs[key], np.arange(total))


def _read(tmp_path, name, image):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = dict(runtime=runtime.id, status="executed", device=runtime.expect)
    (tmp_path / "pixels.bin").write_bytes(image.tobytes())
    outputs = {}
    result = vulkan_draws._readback(
        tmp_path / "job", record, "00-native", outputs, name, runtime
    )
    return result["outcome"], outputs


def test_another_first_corner_cannot_pass_or_hide_wrong_winding(tmp_path):
    name = "tessellation-evaluation"
    expected = vulkan_draws.expected(name).reshape(4, 4, 4)
    rotated = expected[:, [1, 2, 0, 3]]
    assert _read(tmp_path, name, rotated) == ("unavailable", {})
    reversed_order = expected[:, [0, 2, 1, 3]]
    assert _read(tmp_path, name, reversed_order)[0] == "diverged"
    rotated[0, 3, 0] ^= np.uint32(1)
    assert _read(tmp_path, name, rotated)[0] == "diverged"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
@pytest.mark.parametrize(
    "name, before, after",
    [
        ("tessellation-evaluation", "[2] *", "[0] *"),
        (evaluation.POINTS, "[2] *", "[0] *"),
        (evaluation.ODD, "[2] *", "[0] *"),
        (evaluation.EVEN, "[2] *", "[0] *"),
        (evaluation.QUADS, "[3] *", "[1] *"),
        (evaluation.ISOLINES, "[1] *", "[0] *"),
        ("tessellation-level-input", "gl_TessLevelOuter[0]", "gl_TessLevelOuter[1]"),
        ("tessellation-winding-cw", "[2] *", "[1] *"),
    ],
)
def test_compare_positions_before_clipping(name, before, after):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources
    assert before in source and before in translated
    bad = translated.replace(before, after)
    order = "cw" if name == "tessellation-winding-cw" else "ccw"
    reversed_order = "ccw" if order == "cw" else "cw"
    # Isolines have no triangle winding. Change their segment spacing instead.
    if name == evaluation.ISOLINES:
        wrong_mode = translated.replace("equal_spacing", "fractional_odd_spacing")
    elif name in evaluation.SPACING:
        spacing = "fractional_even" if name == evaluation.EVEN else "fractional_odd"
        wrong_mode = translated.replace(f"{spacing}_spacing", "equal_spacing")
    elif name == evaluation.POINTS:
        wrong_mode = translated.replace(", point_mode", "")
    else:
        wrong_mode = translated.replace(
            "spacing, " + order, "spacing, " + reversed_order
        )
    last = {evaluation.QUADS: 3, evaluation.ISOLINES: 1}.get(name, 2)
    controls = [
        (source, bad),
        (source.replace(before, after), bad),
        (source, wrong_mode),
        (source.replace("location = 0", "location = 1"), translated),
        (source, translated.replace(f"[{last}] *", f"[{last + 1}] *")),
    ]
    if name == evaluation.ISOLINES:
        # The Vulkan reader slots lines by value. Exchanging their Y
        # coordinates leaves the original two-line frame unchanged.
        def exchanged(text):
            y = "gl_TessCoord.y" if "gl_TessCoord.y" in text else "coord.y"
            assert text.count(y) == 1
            return text.replace(y, f"(0.5 - {y})")

        controls.extend(
            ((source, exchanged(translated)), (exchanged(source), translated))
        )
    if name in evaluation.SPACING:
        # Keep all boundary coordinates exact. Only the fourth lane of
        # interior vertices is wrong on the second patch.
        damaged = translated.replace(
            "inPosition[0]",
            "(inPosition[0] + (inPosition[0] - vec4(2)) * vec4(0, 0, 0, 1)"
            " * gl_TessCoord.y * gl_TessCoord.z)",
        )
        controls.append((source, damaged))
    assert all(pair != row.sources for pair in controls)
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    if name == evaluation.ISOLINES:
        wrong_line, bad_reference = checked[-2:]
        assert wrong_line.outcome == "wrong" and wrong_line.runtime == runtime.id
        # All 64 original words agree. Only the new patch changed slots.
        assert "8 output words differ. The first, word 64," in wrong_line.detail
        assert (
            not bad_reference.runtime and "native probe diverged" in bad_reference.unrun
        )
        checked = checked[:-2]
    if name in evaluation.SPACING:
        assert (
            checked[-1].outcome == "wrong" and checked[-1].runtime == runtime.id
        ), checked[-1].unrun
        assert execution.failure(checked[-1].detail) == execution.DIVERGED
        checked = checked[:-1]
    good, wrong, both, rebound, untrusted, unsafe = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert (
        rebound.outcome == "wrong"
        and execution.failure(rebound.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun
    assert not unsafe.runtime and "supplied corners" in unsafe.unrun


@pytest.mark.parametrize("name,size", [(evaluation.QUADS, 4), (evaluation.ISOLINES, 2)])
def test_evaluation_reads_only_the_supplied_patch(name, size):
    code = _MODULE.replace("Triangles", evaluation.domain(name).capitalize())
    if name == evaluation.ISOLINES:
        code = "\n".join(
            line.replace(" %inner %position", " %position")
            for line in code.splitlines()
            if line.startswith("OpEntryPoint") or "%inner" not in line
        )
    code = code.replace(
        "%size =",
        f"%last = OpConstant %int {size-1}\n%end = OpConstant %int {size}\n%size =",
    )
    access = "OpAccessChain %f %corners %last"
    code = code.replace("OpAccessChain %f %corners %two", access)
    assert evaluation.entry(code, name, "glsl") == ("evaluate", 0)
    for invalid in (access.replace("%last", "%end"), "OpLoad %points %corners"):
        with pytest.raises(vulkan_vertices.IndirectOutput, match="supplied corners"):
            evaluation.entry(code.replace(access, invalid), name, "glsl")
    entire = code.replace("OpTypeArray %vec4 %size", "OpTypeArray %vec4 %end").replace(
        access, "OpLoad %points %corners"
    )
    assert evaluation.entry(entire, name, "glsl") == ("evaluate", 0)


@pytest.mark.parametrize(
    "name,topology,other",
    [
        (evaluation.QUADS, "triangle_ccw", "line"),
        (evaluation.ISOLINES, "line", "triangle_ccw"),
    ],
)
def test_hull_and_domain_probe_must_agree(name, topology, other):
    code = f'[partitioning("integer")] [outputtopology("{topology}")]'
    assert evaluation.control_modes(code, name)
    assert not evaluation.control_modes(code.replace(topology, other), name)


@pytest.mark.parametrize("name", [evaluation.QUADS, evaluation.ISOLINES])
def test_legal_alternate_orders_remain_unmeasured_and_guards_are_required(
    tmp_path, name
):
    reference = vulkan_draws.expected(name).reshape(4, 4, 4)
    changed = reference.copy()
    if name == evaluation.QUADS:
        # Two triangles sharing the opposite diagonal.
        changed[0] = np.asarray(
            [[-11, -12, -13, -14], [0, 2, 3, 0], [0, 3, 1, 0], [-11, -12, -13, -14]],
            dtype="<f4",
        ).view("<u4")
        assert _read(tmp_path, name, changed) == ("unavailable", {})
        changed[0, 1, :3] = changed[0, 1, [0, 2, 1]]
        assert _read(tmp_path, name, changed)[0] == "diverged"
        changed = reference.copy()
        changed[0, 0, :3] = np.roll(changed[0, 0, :3], 1)
    else:
        changed[0, 1, :2] = changed[0, 1, [1, 0]]
    assert _read(tmp_path, name, changed) == ("unavailable", {})
    changed[0, 2, 0] ^= np.uint32(1)
    assert _read(tmp_path, name, changed)[0] == "diverged"


@pytest.mark.parametrize("language", ["rust", "spirv"])
def test_isolines_can_leave_only_the_order_to_the_fixture(language):
    code = """OpExecutionMode %entry Isolines
OpExecutionMode %entry SpacingEqual
"""

    def modes(text, name=evaluation.ISOLINES):
        evaluation._modes(text, name, language, "%entry")

    modes(code)
    modes(code + "OpExecutionMode %entry VertexOrderCcw")
    for change in (
        code.replace("SpacingEqual", "SpacingFractionalOdd"),
        code.splitlines()[0],
        code + "OpExecutionMode %entry VertexOrderCw",
        code + "OpExecutionMode %entry PointMode",
    ):
        with pytest.raises(InterfaceChanged):
            modes(change)
    with pytest.raises(InterfaceChanged):
        modes(code.replace("Isolines", "Quads"), evaluation.QUADS)


def test_point_mode_requires_its_execution_mode_and_fixed_slots(tmp_path):
    point = "OpExecutionMode %entry PointMode"
    with pytest.raises(InterfaceChanged):
        evaluation.entry(_MODULE, evaluation.POINTS, "glsl")
    assert evaluation.entry(_MODULE + "\n" + point, evaluation.POINTS, "glsl") == (
        "evaluate",
        0,
    )
    with pytest.raises(InterfaceChanged):
        evaluation.entry(_MODULE + "\n" + point, _NAME, "glsl")
    reference = vulkan_draws.expected(evaluation.POINTS).reshape(4, 4, 4)
    # A cyclic shift is legal for a triangle. In point mode each corner
    # has its own pixel, regardless of submission order.
    assert (
        _read(tmp_path, evaluation.POINTS, reference[:, [1, 2, 0, 3]])[0] == "diverged"
    )


@pytest.mark.parametrize("language", ("glsl", "rust", "spirv"))
@pytest.mark.parametrize(
    "name,mode",
    [
        (evaluation.EVEN, "SpacingFractionalEven"),
        (evaluation.ODD, "SpacingFractionalOdd"),
    ],
)
def test_fractional_spacing_requires_the_declared_mode_and_profile(
    language, name, mode
):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert feature.group == f"ExecutionMode.{mode}"
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert feature.target == (rustgpu.EVALUATION_CORE if language == "rust" else "")
    for change in (
        dict(group="ExecutionMode.SpacingEqual"),
        dict(category="stage"),
        dict(stage="tessellation-control"),
        dict(target="vulkan"),
        dict(language="hlsl"),
        dict(language="slang"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for partner in ("glsl", "rust", "spirv", "wgsl", "hlsl", "slang"):
        target = rustgpu.EVALUATION_CORE if partner == "rust" else ""
        pair = replace(row, direction=PAIR, into=partner, partner_target=target)
        assert vulkan_draws.accepts(pair) == (
            partner in {"glsl", "rust", "spirv"} - {language}
        )
        assert not vulkan_draws.accepts(
            replace(pair, partner_target=rustgpu.GEOMETRY_CORE)
        )
    exact = _MODULE.replace("SpacingEqual", mode)
    assert evaluation.entry(exact, name, language) == ("evaluate", 0)
    for other in ("", "SpacingEqual", *evaluation.SPACING.values()):
        if other != mode:
            with pytest.raises(InterfaceChanged):
                evaluation.entry(exact.replace(mode, other), name, language)


@pytest.mark.parametrize("name,count", [(evaluation.EVEN, 6), (evaluation.ODD, 7)])
def test_fractional_spacing_checks_each_triangle_patch_and_guard(tmp_path, name, count):
    image = vulkan_draws.expected(name).reshape(2, 8, 4)
    assert _read(tmp_path, name, image)[0] == "preserved"
    for patch, pixels in enumerate(image.view("<f4")):
        triangles = pixels[:count]
        assert len(set(map(tuple, triangles[:, :3]))) == count
        assert (triangles[:, 3] == patch).all()
        assert (pixels[count:] == [-11, -12, -13, -14]).all()
    rotated = image.copy()
    rotated[1, 0] = image[1, 0, [1, 2, 0, 3]]
    assert _read(tmp_path, name, rotated) == ("unavailable", {})
    rotated[1, 0] = image[1, 0, [1, 0, 2, 3]]
    assert _read(tmp_path, name, rotated)[0] == "diverged"
    rotated[1, -1] = image[1, -1, [1, 2, 0, 3]]
    rotated[1, 0] = image[1, 0]
    assert _read(tmp_path, name, rotated)[0] == "diverged"
    for i in range(image.size):
        damaged = image.copy()
        damaged.flat[i] ^= np.uint32(1)
        assert _read(tmp_path, name, damaged)[0] == "diverged"


def test_fractional_spacing_uses_only_the_unadorned_triangle_interface():
    from tests.conformance import vulkan_patches

    with pytest.raises(ValueError):
        vulkan_patches.reader(4, points=True, fractional=True)
    with pytest.raises(ValueError):
        vulkan_patches.control(hull_modes=True, fractional=True)


def test_one_line_patch_keeps_every_guard_and_endpoint():
    from tests.conformance import vulkan_patches

    with pytest.raises(ValueError):
        vulkan_patches.control(domain="quads", single_first=True)
    with pytest.raises(ValueError):
        vulkan_patches.expected(single_first=True)
    name = evaluation.ISOLINES
    original = vulkan_draws.expected(name)
    expected = vulkan_draws.expected(name, single_first=True)
    assert original[:4].tolist() == expected[:4].tolist()
    assert original[4:8].tolist() != expected[4:8].tolist() == expected[8:12].tolist()
    assert original[8:].tolist() == expected[8:].tolist()
    for index in (0, 4, 8, 12, 16, 20, 24, 28):
        changed = expected.copy()
        changed[index : index + 2] = expected[index : index + 2][::-1]
        # Only active lines can have an alternative legal endpoint order.
        assert evaluation.alternate(name, changed, expected) == (index in (0, 16, 20))


def test_one_patch_input_at_location_one_and_separate_corner_array():
    module = _MODULE.replace("%inner %position", "%inner %extra %position")
    module = module.replace(
        "OpDecorate %position",
        "OpDecorate %extra Location 1\nOpDecorate %extra Patch\nOpDecorate %position",
    )
    module = module.replace(
        "%position = OpVariable", "%extra = OpVariable %f Input\n%position = OpVariable"
    )
    module = module.replace(
        "OpStore %position %value",
        "%read = OpLoad %vec4 %extra\nOpStore %position %read",
    )
    for language in ("glsl", "spirv"):
        assert evaluation.entry(module, evaluation.PATCH_INPUT, language) == (
            "evaluate",
            0,
        )
        for before, after in (
            ("OpDecorate %extra Patch", ""),
            ("OpDecorate %extra Patch", "OpDecorate %corners Patch"),
            ("Location 1", "Location 2"),
            ("%extra = OpVariable %f", "%extra = OpVariable %a"),
            ("%extra = OpVariable %f", "%extra = OpVariable %b"),
            ("%inner %extra %position", "%inner %position"),
        ):
            assert before in module
            with pytest.raises(InterfaceChanged):
                evaluation.entry(
                    module.replace(before, after), evaluation.PATCH_INPUT, language
                )
        with pytest.raises(InterfaceChanged):
            evaluation.entry(module, _NAME, language)
    with pytest.raises(InterfaceChanged):
        evaluation.entry(module, evaluation.PATCH_INPUT, "hlsl")

    # DXC places the shared vector first and leaves the spacing and
    # winding modes to the hull. Require three actual domain points.
    dxc = (
        module.replace("OpExecutionMode %entry VertexOrderCcw\n", "")
        .replace("OpExecutionMode %entry SpacingEqual\n", "")
        .replace("%size = OpConstant %int 32", "%size = OpConstant %int 3")
        .replace("%corners Location 0", "%corners Location 1")
        .replace("%extra Location 1", "%extra Location 0")
    )
    assert evaluation.entry(dxc, evaluation.PATCH_INPUT, "hlsl") == ("evaluate", 0)
    for old, new in (
        ("%size = OpConstant %int 3", "%size = OpConstant %int 1"),
        ("%size = OpConstant %int 3", "%size = OpConstant %int 32"),
        ("%extra Location 0", "%extra Location 1"),
        ("%corners Location 1", "%corners Location 0"),
        ("OpDecorate %extra Patch", ""),
    ):
        assert old in dxc
        with pytest.raises(InterfaceChanged):
            evaluation.entry(dxc.replace(old, new), evaluation.PATCH_INPUT, "hlsl")


@pytest.mark.parametrize(
    ("language", "partner"), [("glsl", "spirv"), ("spirv", "glsl")]
)
def test_patch_evaluation_requires_two_matching_vector_profiles(language, partner):
    feature = construct_feature(language, evaluation.PATCH_INPUT)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=partner)
    for item in row, replace(row, direction="output"), pair:
        assert execution.executable(item)
        assert vulkan_draws.accepts(item)
        for change in (
            dict(group="ExecutionModel.TessellationEvaluation"),
            dict(category="stage"),
            dict(stage="tessellation-control"),
            dict(target="vulkan"),
        ):
            assert not vulkan_draws.accepts(
                replace(item, feature=replace(feature, **change))
            )
    assert not vulkan_draws.accepts(replace(pair, partner_target="vulkan"))
    for other in ("hlsl", "slang", "rust", "wgsl", "gles"):
        assert not vulkan_draws.accepts(replace(pair, into=other))
    for other in ("slang", "rust", "wgsl", "gles"):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, language=other))
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_the_patch_vector_is_independent_of_the_first_corner():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    # Both are triangles but only one pipeline supplies a per-patch vector.
    # Run them in one batch so reusing the first control shader is observable.
    ordinary, row = (
        runner.run_output(construct_feature("glsl", name), "glsl")
        for name in ("tessellation-evaluation", evaluation.PATCH_INPUT)
    )
    source, translation = row.sources
    assert "extra *" in source and "constants.extra *" in translation
    swapped = translation.replace("constants.extra *", "te_in_position[0] *")
    changed = source.replace("extra *", "position[0] *")
    checked, used = execution.run(
        [
            ordinary,
            row,
            replace(row, sources=(source, swapped)),
            replace(row, sources=(changed, swapped)),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id]
    standard, good, wrong, both = checked
    assert all(
        item.runtime == runtime.id and item.outcome == "supported"
        for item in (standard, good)
    )
    assert wrong.runtime == runtime.id and wrong.outcome == "wrong"
    assert "16 output words differ" in wrong.detail
    assert not both.runtime and "native probe diverged" in both.unrun


@pytest.mark.parametrize("language", ("hlsl", "slang"))
def test_patch_domain_profiles_require_both_compilers(language):
    name = evaluation.PATCH_INPUT
    source = construct_feature(language, name)
    direct = Result(source, "input", "supported", sources=("native", "translated"))
    assert vulkan_draws.accepts(direct)
    assert vulkan_draws.accepts(replace(direct, direction="output"))
    wrong = replace(source, target="" if source.target else "hlsl")
    assert not vulkan_draws.accepts(replace(direct, feature=wrong))
    for target in ("glsl", "spirv", "slang" if language == "hlsl" else "hlsl"):
        feature = construct_feature(target, name)
        row = replace(
            direct, direction=PAIR, into=target, partner_target=feature.target
        )
        assert vulkan_draws.accepts(row) and execution.executable(row)
        assert not vulkan_draws.accepts(replace(row, reference=language))
        assert not vulkan_draws.accepts(
            replace(row, partner_target="" if feature.target else "hlsl")
        )
        if target in ("glsl", "spirv"):
            # The reverse translations declare just one point.
            inverse = replace(
                row, feature=feature, into=language, partner_target=source.target
            )
            assert not vulkan_draws.accepts(inverse)
        if language == "slang":
            active = replace(row, runtime="vulkan-lavapipe")
            assert {"slangc", "dxc"} <= execution.comparison_tools([active])
            assert {"slangc", "dxc"} <= vulkan_draws.tools([active])


def test_full_hull_domain_and_generated_single_entry_stay_distinct():
    source = probes.build(
        construct_feature("hlsl", evaluation.PATCH_INPUT), "hlsl"
    ).source
    prototype = "PatchConstants patch_constants(InputPatch<ControlPoint, 3> patch)"
    assert prototype in source
    repeated = source.replace(prototype, prototype + ";\n" + prototype)
    assert not evaluation.patch_domain(repeated)
    repeated = repeated.replace(
        "ControlPoint hull_main", '[shader("hull")] ControlPoint hull_main'
    )
    assert evaluation.patch_domain(repeated)
    assert not evaluation.patch_domain(repeated.replace(", 3>", ", 1>", 1))
    assert not evaluation.patch_domain(repeated.replace("patch_constants", "other", 1))
    assert not evaluation.patch_domain(repeated, domain_only=True)

    standalone = (
        source[: source.index(prototype)] + source[source.rindex('[domain("tri")]') :]
    )
    standalone = standalone.replace("float4 main(", '[shader("domain")] float4 main(')
    assert evaluation.patch_domain(standalone, domain_only=True)
    assert not evaluation.patch_domain(standalone)
    for old, new in (
        ("ControlPoint, 3", "ControlPoint, 32"),
        ("ControlPoint, 3", "ControlPoint, 1"),
        ('domain("tri")', 'domain("quad")'),
        ('[shader("domain")]', '[shader("hull")]'),
        ('[shader("domain")]', '[shader("domain")][outputcontrolpoints(3)]'),
    ):
        assert old in standalone
        assert not evaluation.patch_domain(
            standalone.replace(old, new), domain_only=True
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_dxc_and_glsl_patch_layouts_survive_the_same_batch(monkeypatch):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not validators.available("spirv") or not all(
        lowering.can_lower(lang) for lang in ("glsl", "hlsl", "slang")
    ):
        pytest.skip("requires DXC, Slang, GLSL and SPIR-V tools")
    name = evaluation.PATCH_INPUT
    jobs = []
    for language in ("hlsl", "slang"):
        feature = construct_feature(language, name)
        jobs.extend((feature, direction, language) for direction in ("input", "output"))
        for target in ("glsl", "spirv", "slang" if language == "hlsl" else "hlsl"):
            jobs.append((feature, PAIR, target, construct_feature(target, name)))
    rows = runner.run(jobs, workers=1)
    assert len(rows) == 10 and all(execution.executable(row) for row in rows)
    for row in rows:
        assert row.sources[0] == probes.build(row.feature, row.feature.language).source
    (pair,) = (
        row for row in rows if row.feature.language == "slang" and row.into == "glsl"
    )
    native, translated = pair.sources
    wrong = native.replace("constants.extra *", "patch[0].position *")
    changed = translated.replace("constants.extra *", "te_in_position[0] *")
    assert wrong != native and changed != translated
    broken = replace(pair, sources=(native, changed))
    both = replace(pair, sources=(wrong, changed))
    results, devices = execution.run([*rows, broken, both], runtime.id, workers=1)
    assert devices == [runtime.id]
    *good, bad, denied = results
    assert len(good) == len(rows)
    assert all(
        item.runtime == runtime.id and item.outcome == "supported" for item in good
    )
    assert bad.runtime == runtime.id and bad.outcome == "wrong"
    assert (
        "slangc (HLSL) then dxc (native) and glslangValidator (translation)"
        in bad.detail
    )
    assert "16 output words differ. The first, word 0," in bad.detail
    assert not denied.runtime and "native probe diverged" in denied.unrun
    command = validators.command
    monkeypatch.setattr(
        validators, "command", lambda tool: () if tool == "slangc" else command(tool)
    )
    (absent,), _ = execution.run([pair], runtime.id, workers=1)
    assert not absent.runtime and "slangc is not installed" in absent.unrun


def test_domain_output_does_not_hide_user_semantics():
    position = "float4 p : POSITION;"
    extra = "float4 e : EXTRA;"
    output = "float4 r : SV_Position;"

    def valid(code):
        return vulkan_control.semantics(code, vulkan_control.EXTRA, domain=True)

    for text in (position + extra + output, position + output + extra):
        assert valid(text)
        assert not vulkan_control.semantics(text, vulkan_control.EXTRA)
        assert not valid(text + output)
        assert not valid(text.replace("EXTRA", "TEXCOORD"))
        assert not valid(text.replace("POSITION", "POSITION1"))
        assert not valid(text.replace("SV_Position", "COLOR"))
    assert not valid(extra + position + output)
