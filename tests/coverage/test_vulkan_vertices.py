"""Vertex draws keep the shader's pre-raster positions, including nonzero indices."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    probes,
    report,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


def _row(language="glsl", name="vertex"):
    feature = construct_feature(language, name)
    return Result(feature, "input", "supported", sources=("native", "translation"))


@pytest.mark.parametrize(
    "name, language",
    [
        (name, lang)
        for name in sorted(vulkan_vertices.PROBES)
        for lang in sorted(vulkan_draws.LANGUAGES)
        if not (name in vulkan_vertices.PARAMETERS and lang == "wgsl")
        and not (name == "invariant-position" and lang in ("hlsl", "slang"))
        and not (name == "draw-index" and lang == "hlsl")
        and not (name == "point-size" and lang in ("wgsl", "hlsl"))
        and not (name == "cull-distance" and lang == "wgsl")
    ],
)
def test_only_the_declared_vertex_interface_is_eligible(name, language):
    row = _row(language, name)
    assert runner._runs(row.feature, language)
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    for change in (
        dict(stage="fragment"),
        dict(target="vulkan"),
        dict(language="metal"),
        (
            dict(group="BuiltIn.Position")
            if name == "invariant-position"
            else dict(name="invariant-position")
        ),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    profile = rustgpu.VERTEX_PROFILES[name] if language == "rust" else ""
    assert row.feature.target == profile
    cell = replace(
        _row("spirv" if language == "glsl" else "glsl", name),
        direction=PAIR,
        into=language,
        partner_target=profile,
    )
    assert execution.executable(cell)
    assert not execution.executable(replace(cell, partner_target=rustgpu.FRAGMENT_CORE))
    if profile:
        assert report._verdict(cell)["rust_profile"] == profile
        assert not execution.executable(replace(cell, partner_target=""))
        assert not execution.executable(
            replace(row, feature=replace(row.feature, target=""))
        )


@pytest.mark.parametrize("name", sorted(vulkan_vertices.PARAMETERS))
def test_explicit_parameters_need_a_matching_native_profile(name):
    row = _row("glsl", name)
    unsupported = ["wgsl"]
    if name == "draw-index":
        unsupported.append("hlsl")
    for lang in unsupported:
        assert not execution.executable(
            replace(row, feature=replace(row.feature, language=lang))
        )
        assert not execution.executable(replace(row, direction=PAIR, into=lang))
    for profile in ("hlsl-vulkan", "directx-12-draw-bases"):
        assert not execution.executable(
            replace(row, direction=PAIR, into="hlsl", partner_target=profile)
        )


def test_rust_and_crossgl_vertex_templates_both_scale_the_input():
    feature = construct_feature("rust", "vertex")
    assert "*out_position = position * 2.0;" in probes.build(feature, "rust").source
    assert (
        "output.position = input.position * 2.0;" in probes.build(
            feature, "crossgl"
        ).source
    )


def test_vertex_and_fragment_comparisons_cannot_cover_for_each_other():
    vertex, fragment = _row(), _row(name="fragment")
    for first, second in [(vertex, fragment), (fragment, vertex)]:
        assert execution.idle([first, replace(second, runtime="vulkan-lavapipe")]) == [
            "glsl"
        ]
    [not_selected], devices = execution.run([vertex], "opengl-llvmpipe")
    assert (
        not devices and not not_selected.runtime and not execution.idle([not_selected])
    )


@pytest.mark.parametrize("target", ["", "spirv"])
def test_draw_replay_requires_fresh_evidence_without_losing_links(target):
    row = replace(_row(), validator="glslangValidator", linked="opengl-llvmpipe")
    if target:
        row = replace(row, direction=PAIR, into=target, linked="")
    stale = replace(row, runtime="vulkan-lavapipe")
    [skipped], devices = execution.run([stale], "opengl-llvmpipe")
    assert not devices
    assert skipped == replace(row, unrun=vulkan_draws.NOT_SELECTED)
    assert "runtime" not in report._verdict(skipped)
    assert not execution.idle([skipped])


def test_draw_replay_rechecks_the_source_and_reports_recovery(monkeypatch):
    import numpy as np

    runtime = "vulkan-lavapipe"
    row = _row()
    prior = replace(row, runtime=runtime)
    held = replace(row, unrun="previous timeout", runtime_failures={runtime: "timeout"})

    def draw(items, selection, root):
        assert selection == runtime
        assert [i for i, _ in items] == [0, 1]
        good = {"runtime": runtime, "outcome": "preserved"}
        invalid = {"runtime": runtime, "outcome": "invalid", "message": "bad input"}
        words = np.arange(64, dtype="<u4")
        output = {"00001-native": words, "00001-translated": words.copy()}
        return {0: (invalid, good, {}), 1: (good, good, output)}, runtime, {}

    monkeypatch.setattr(vulkan_draws, "run", draw)
    [blocked, recovered], devices = execution.run([prior, held], runtime)
    assert devices == [runtime]
    assert not blocked.runtime and blocked.unrun.startswith(
        f"on {runtime}, its native probe"
    )
    assert "bad input" in blocked.unrun and execution.idle([blocked]) == ["glsl"]
    assert recovered == prior
    assert held.runtime_failures == {runtime: "timeout"}


def test_naga_only_keeps_clip_space_for_the_vertex_capture(monkeypatch):
    commands = []

    def compile_shader(command, scratch):
        commands.append(command)
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "command", lambda tool: (tool,))
    monkeypatch.setattr(validators, "run", compile_shader)
    monkeypatch.setattr(
        lowering.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="assembly"),
    )
    lowering.lower("wgsl", "", stage="vertex")
    vulkan_draws._lower("wgsl", "", "")
    vulkan_draws._lower("wgsl", "", "", "vertex")
    assert [("--keep-coordinate-space" in c) for c in commands] == [False, False, True]


_PLAIN = """OpEntryPoint Vertex %1 "draw" %2 %3
OpDecorate %2 Location 0
OpDecorate %3 BuiltIn Position
%4 = OpTypeFloat 32
%5 = OpTypeVector %4 4
%6 = OpTypePointer Input %5
%7 = OpTypePointer Output %5
%2 = OpVariable %6 Input
%3 = OpVariable %7 Output
"""
_BLOCK = (
    _PLAIN.replace(
        "OpDecorate %3 BuiltIn Position",
        """OpDecorate %8 Block
OpMemberDecorate %8 0 BuiltIn Position
OpMemberDecorate %8 1 BuiltIn PointSize
OpMemberDecorate %8 2 BuiltIn ClipDistance
OpMemberDecorate %8 3 BuiltIn CullDistance""",
    ).replace("Output %5", "Output %8")
    + """%9 = OpTypeInt 32 0
%10 = OpConstant %9 1
%11 = OpTypeArray %4 %10
%8 = OpTypeStruct %5 %4 %11 %11
"""
)


def test_only_exact_position_and_per_vertex_layouts_can_select_the_reader():
    assert vulkan_vertices.entry(_PLAIN, "vertex", "hlsl") == ("draw", 0, False)
    assert vulkan_vertices.entry(_BLOCK, "vertex", "glsl") == ("draw", 4, False)
    for source in (
        _PLAIN.replace("Vertex", "Fragment"),
        _PLAIN.replace("Location 0", "Location 1"),
        _PLAIN.replace("OpTypeFloat 32", "OpTypeFloat 16"),
        _PLAIN.replace("OpTypeVector %4 4", "OpTypeVector %4 3"),
        _PLAIN.replace("BuiltIn Position", "BuiltIn PointSize"),
        _PLAIN + "OpDecorate %2 Location 0\n",
        _PLAIN + "%8 = OpVariable %6 Uniform\n",
        _PLAIN + "OpExecutionMode %1 Xfb\n",
        _BLOCK.replace("ClipDistance", "CullDistance"),
        _BLOCK.replace("OpConstant %9 1", "OpConstant %9 2"),
        _BLOCK.replace("OpTypeStruct %5 %4", "OpTypeStruct %5 %5"),
        _BLOCK + "OpMemberDecorate %8 0 Invariant\n",
        _BLOCK + "OpMemberDecorate %8 4 BuiltIn PointSize\n",
        _BLOCK + "OpGroupDecorate %8 %2\n",
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_vertices.entry(source, "vertex", "glsl")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(_PLAIN, "instance-index", "hlsl")


@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_directx_indexed_position_semantic_cannot_move_to_another_slot(
    tmp_path, language
):
    source = "float4 main(float4 p : POSITION1) : SV_Position {return p;} // float4 p : POSITION0"
    module, reason = vulkan_draws._module(
        tmp_path / "bad", language, source, "vertex", 0, ""
    )
    assert module is None and reason["outcome"] == "interface-changed"


@pytest.mark.parametrize("origin", ["glsl", "gles", "wgsl", "rust", "spirv"])
def test_inclusive_slang_vertex_input_keeps_only_an_inactive_signed_base(origin):
    plain = _PLAIN.replace('"draw" %2 %3', '"draw" %2 %3 %10') + """%8 = OpTypeInt 32 1
%9 = OpTypePointer Input %8
%10 = OpVariable %9 Input
OpDecorate %10 BuiltIn VertexIndex
%1 = OpFunction %12 None %13
%14 = OpLoad %5 %2
OpStore %3 %14
OpFunctionEnd
"""
    retained = plain + """%11 = OpVariable %9 Input
OpDecorate %11 BuiltIn BaseVertex
"""
    active = retained.replace('"draw" %2 %3 %10', '"draw" %2 %3 %10 %11')
    entry = vulkan_vertices.entry
    assert entry(retained, "vertex-index", "slang", origin) == ("draw", 0, True)
    for wrong in (
        plain,
        active,
        retained.replace("OpTypeInt 32 1", "OpTypeInt 32 0"),
        retained.replace("BaseVertex", "BaseInstance"),
        retained + "%15 = OpLoad %8 %11\n",
        retained + "%16 = OpVariable %9 Input\nOpDecorate %16 BuiltIn BaseVertex\n",
    ):
        with pytest.raises(InterfaceChanged):
            entry(wrong, "vertex-index", "slang", origin)
    for active_origin in ("hlsl", "slang", "crossgl"):
        assert entry(active, "vertex-index", "slang", active_origin) == (
            "draw",
            0,
            True,
        )
        with pytest.raises(InterfaceChanged):
            entry(retained, "vertex-index", "slang", active_origin)


def test_vertex_strictly_rejects_undeclared_index_inputs_and_active_point_size():
    index = _PLAIN.replace('"draw" %2 %3', '"draw" %2 %3 %10') + """%8 = OpTypeInt 32 0
%9 = OpTypePointer Input %8
%10 = OpVariable %9 Input
OpDecorate %10 BuiltIn InstanceIndex
"""
    assert vulkan_vertices.entry(index, "instance-index", "hlsl") == ("draw", 0, False)
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(index, "vertex-index", "hlsl")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(index, "instance-index", "slang")
    based = (
        index.replace('"draw" %2 %3 %10', '"draw" %2 %3 %10 %11')
        + """%11 = OpVariable %9 Input
OpDecorate %11 BuiltIn BaseInstance
"""
    )
    assert vulkan_vertices.entry(based, "instance-index", "slang") == ("draw", 0, True)
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(
            based.replace("BaseInstance", "BaseVertex"), "instance-index", "slang"
        )
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(based, "instance-index", "hlsl")
    point = _PLAIN + """%8 = OpTypePointer Output %4
%9 = OpVariable %8 Output
OpDecorate %9 BuiltIn PointSize
"""
    assert vulkan_vertices.entry(point, "vertex", "spirv") == ("draw", 0, False)
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(
            point.replace('"draw" %2 %3', '"draw" %2 %3 %9'), "vertex", "spirv"
        )


def test_three_member_per_vertex_blocks_are_preserved_for_glsl_330():
    old = _BLOCK.replace("OpMemberDecorate %8 3 BuiltIn CullDistance\n", "").replace(
        " %11 %11", " %11"
    )
    assert vulkan_vertices.entry(old, "vertex", "glsl") == ("draw", 3, False)
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(
            old.replace("ClipDistance", "CullDistance"), "vertex", "glsl"
        )


def test_capture_readback_includes_unwritten_pixels(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = dict(status="executed", runtime=runtime.id, device=runtime.expect)
    expected = vulkan_vertices.expected("vertex-index")
    for i, label in [(0, "(0, 0)"), (63, "(3, 3)")]:
        words = expected.copy()
        words[i] = 0
        (tmp_path / "pixels.bin").write_bytes(words.tobytes())
        result = vulkan_draws._readback(
            tmp_path / "execute.json",
            record,
            "00000-native",
            {},
            "vertex-index",
            runtime,
        )
        assert result["outcome"] == "diverged"
        assert label in result["comparison"]["reason"]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name, before, after, missing, count, first",
    [
        ("vertex", "position * 2.0", "position * 3.0", "position * 2.0", 16, 16),
        ("invariant-position", "position * 2.0", "position * 3.0", "", 16, 16),
        (
            "base-vertex",
            "gl_BaseVertex",
            "(gl_BaseVertex & 2)",
            "gl_BaseInstance",
            3,
            20,
        ),
        (
            "base-instance",
            "gl_BaseInstance",
            "(gl_BaseInstance & 2)",
            "gl_BaseVertex",
            3,
            20,
        ),
        ("draw-index", "gl_DrawID", "(gl_DrawID & 2)", "gl_BaseInstance", 2, 20),
        ("vertex-index", "gl_VertexID", "(gl_VertexID & 2)", "gl_InstanceID", 2, 20),
        (
            "instance-index",
            "gl_InstanceID",
            "(gl_InstanceID & 2)",
            "gl_VertexID",
            2,
            20,
        ),
    ],
)
def test_capture_observes_all_clip_components_and_the_exact_index(
    name, before, after, missing, count, first
):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    assert before in native and before in translated

    def mismatch(source):
        if name == "vertex":
            assert "location = 0" in source
            return source.replace("location = 0", "location = 1")
        if name == "invariant-position":
            assert "invariant gl_Position;" in source
            return source.replace("invariant gl_Position;", "")
        return source.replace(before, missing)

    # GLSL 4.40 emits the ARB spelling. Mutate the entire name so the
    # control remains a legal draw with an observably different index.
    spelling = before + "ARB" if before + "ARB" in translated else before
    wrong_source = translated.replace(spelling, after.replace(before, spelling))
    controls = [
        (native, wrong_source),
        (native.replace(before, after), wrong_source),
        (native, mismatch(translated)),
        (mismatch(native), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, both, swapped, untrusted = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert f"{count} output words differ. The first, word {first}" in wrong.detail
    assert not both.runtime and "native probe diverged" in both.unrun
    assert (
        swapped.outcome == "wrong"
        and execution.failure(swapped.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.parametrize(
    "name, source, target, needs_base",
    [
        ("vertex-index", "hlsl", "glsl", True),
        ("vertex-index", "glsl", "glsl", False),
        ("vertex-index", "slang", "rust", True),
        ("vertex-index", "wgsl", "rust", False),
        ("instance-index", "crossgl", "spirv", True),
        ("instance-index", "spirv", "spirv", False),
        ("instance-index", "rust", "glsl", True),
        ("instance-index", "hlsl", "glsl", False),
    ],
)
def test_the_source_contract_fixes_whether_a_base_input_is_required(
    name, source, target, needs_base
):
    kind = "Vertex" if name == "vertex-index" else "Instance"
    plain = _PLAIN.replace('"draw" %2 %3', '"draw" %2 %3 %10') + f"""%8 = OpTypeInt 32 0
%9 = OpTypePointer Input %8
%10 = OpVariable %9 Input
OpDecorate %10 BuiltIn {kind}Index
"""
    based = (
        plain.replace('"draw" %2 %3 %10', '"draw" %2 %3 %10 %11')
        + f"""%11 = OpVariable %9 Input
OpDecorate %11 BuiltIn Base{kind}
"""
    )
    right, wrong = (based, plain) if needs_base else (plain, based)
    _, _, required = vulkan_vertices.entry(right, name, target, source)
    assert required == (needs_base or target == "rust")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(wrong, name, target, source)


def test_draw_parameters_are_not_an_unconditional_extension():
    shader = "OpCapability Shader\nOpCapability DrawParameters\n"
    extended = shader + 'OpExtension "SPV_KHR_shader_draw_parameters"\n'
    accepts = vulkan_draws._supported_module
    assert accepts(extended, "", "instance-index", parameters=True, language="spirv")

    def spirv(text):
        return accepts(text, "", "base-vertex", parameters=True, language="spirv")

    assert spirv("; Version: 1.3\n" + shader)
    assert spirv("; Version: 1.0\n" + extended)
    assert not spirv("; Version: 1.2\n" + shader)
    assert not spirv("; Version: 1.3\nOpCapability Shader\n")
    assert not spirv(
        "; Version: 1.3\n" + shader + 'OpExtension "SPV_KHR_8bit_storage"\n'
    )
    assert not accepts(extended, "", "instance-index", language="spirv")
    assert not accepts(extended, "", "vertex-index", parameters=True, language="glsl")
    assert accepts(shader, "", "vertex-index", parameters=True, language="glsl")
    assert not accepts(shader, "", "vertex")
    assert not accepts(
        extended + "OpCapability Int16\n",
        "",
        "instance-index",
        parameters=True,
        language="spirv",
    )


@pytest.mark.parametrize("language", ["slang", "hlsl"])
@pytest.mark.parametrize(
    "source,wrong",
    [
        ("glsl", "POSITION"),
        ("crossgl", "TEXCOORD0"),
        ("wgsl", "TEXCOORD1"),
        ("gles", "POSITION"),
        ("gles", "TEXCOORD1"),
    ],
)
def test_directx_semantics_depend_on_the_source_layout(
    tmp_path, language, source, wrong
):
    text = f"float4 main(float4 p : {wrong}) : SV_Position {{return p;}}"
    module, reason = vulkan_draws._module(
        tmp_path / "bad", language, text, "vertex", 0, "", source
    )
    assert module is None and reason["outcome"] == "interface-changed"


@pytest.mark.parametrize(
    ("language", "name"),
    [
        ("hlsl", "point-size"),
        ("wgsl", "point-size"),
        ("wgsl", "cull-distance"),
        ("hlsl", "invariant-position"),
        ("slang", "invariant-position"),
    ],
)
def test_vertex_output_requires_an_existing_language_probe(language, name):
    row = _row("glsl", name)
    assert not execution.executable(
        replace(row, feature=replace(row.feature, language=language))
    )
    assert not execution.executable(replace(row, direction=PAIR, into=language))


@pytest.mark.parametrize(
    "name,member,tail",
    [("point-size", 1, ""), ("clip-distance", 2, " %30"), ("cull-distance", 3, " %30")],
)
def test_per_vertex_declarations_need_actual_output_stores(name, member, tail):
    module = _BLOCK + f"""%30 = OpConstant %9 0
%12 = OpConstant %9 {member}
%35 = OpConstant %9 {3 if member == 2 else 2}
%13 = OpConstant %4 2
%14 = OpTypePointer Output %4
%31 = OpTypePointer Output %5
%32 = OpConstantNull %5
%1 = OpFunction %15 None %16
%17 = OpLabel
%33 = OpAccessChain %31 %3 %30
OpStore %33 %32
%18 = OpAccessChain %14 %3 %12{tail}
OpStore %18 %13
OpReturn
OpFunctionEnd
"""
    assert vulkan_vertices.entry(module, name, "glsl") == ("draw", 4, False)
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(module + "OpDecorate %11 ArrayStride 4\n", name, "rust")
    for changed in (
        module.replace("OpStore %18 %13", ""),
        module.replace("OpStore %33 %32", ""),
        module.replace("OpReturn", "%34 = OpUndef %5\nOpStore %33 %34\nOpReturn"),
        module.replace(f"%3 %12{tail}", "%3 %35 %30"),
        module.replace("OpConstant %4 2", "OpUndef %4"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_vertices.entry(changed, name, "glsl")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(_BLOCK, name, "glsl")
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_vertices.entry(module.replace("%3 %30", "%3 %30 %30"), name, "glsl")
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_vertices.entry(
            module.replace("OpStore %18 %13", "OpStore %3 %13"), name, "glsl"
        )
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_vertices.entry(
            module.replace("OpLabel", "OpLabel\nOpBranchConditional %90 %91 %92"),
            name,
            "glsl",
        )


def _clip_vertex():
    return (
        _PLAIN.replace('"draw" %2 %3', '"draw" %2 %3 %8')
        + """OpDecorate %8 BuiltIn ClipDistance
OpDecorate %9 ArrayStride 4
%10 = OpTypeInt 32 0
%11 = OpConstant %10 1
%9 = OpTypeArray %4 %11
%12 = OpTypePointer Output %9
%8 = OpVariable %12 Output
%13 = OpConstantNull %9
%17 = OpConstantNull %5
%1 = OpFunction %14 None %15
%16 = OpLabel
OpStore %3 %17
OpStore %8 %13
OpReturn
OpFunctionEnd
"""
    )


def test_naga_clip_distance_requires_a_single_tightly_packed_float():
    module = _clip_vertex()
    assert vulkan_vertices.entry(module, "clip-distance", "wgsl") == ("draw", 0, False)
    for changed in (
        module.replace("OpStore %3 %17", ""),
        module.replace("ArrayStride 4", "ArrayStride 8"),
        module.replace("OpConstant %10 1", "OpConstant %10 2"),
        module.replace("OpTypeArray %4", "OpTypeArray %10"),
        module.replace("ClipDistance", "CullDistance"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_vertices.entry(changed, "clip-distance", "wgsl")


def test_rust_distance_array_layout_is_only_allowed_on_a_local_copy():
    module = _clip_vertex().replace(
        "OpDecorate %9 ArrayStride 4",
        "OpDecorate %18 ArrayStride 4\n%18 = OpTypeArray %4 %11",
    )
    assert vulkan_vertices.entry(module, "clip-distance", "rust") == ("draw", 0, False)
    for changed in (
        module.replace("ArrayStride 4", "ArrayStride 8"),
        module.replace("OpTypeArray %4 %11", "OpTypeArray %10 %11", 1),
        module.replace("OpDecorate %18", "OpDecorate %9"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_vertices.entry(changed, "clip-distance", "rust")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(module, "clip-distance", "glsl")


def test_dxc_distance_offset_requires_both_literal_zeros():
    module = (
        _clip_vertex()
        .replace("OpDecorate %9 ArrayStride 4", "")
        .replace(
            "OpStore %8 %13",
            """%18 = OpTypePointer Output %4
%19 = OpConstant %10 0
%20 = OpIAdd %10 %19 %19
%21 = OpAccessChain %18 %8 %20
%22 = OpConstant %4 2
OpStore %21 %22""",
        )
    )
    assert vulkan_vertices.entry(module, "clip-distance", "hlsl") == ("draw", 0, False)
    for changed in (
        module.replace("%19 %19", "%11 %19"),
        module.replace("%19 %19", "%19 %11"),
        module.replace("OpConstant %10 0", "OpSpecConstant %10 0"),
    ):
        with pytest.raises(vulkan_vertices.IndirectOutput):
            vulkan_vertices.entry(changed, "clip-distance", "hlsl")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name,field",
    [
        ("point-size", "gl_PointSize"),
        ("clip-distance", "gl_ClipDistance[0]"),
        ("cull-distance", "gl_CullDistance[0]"),
    ],
)
def test_vertex_output_scalar_and_position_are_independently_observable(name, field):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def change(text, attribute, value):
        assignment = next(
            line for line in text.splitlines() if f"{attribute} =" in line
        )
        return text.replace(assignment, f"    {attribute} = {value};" if value else "")

    bad = change(translated, field, "1.0")
    controls = [
        (native, bad),
        (native, change(translated, "gl_Position", "position * 3.0")),
        (native, change(translated, field, None)),
        (native, change(translated, "gl_Position", None)),
        (change(native, field, "1.0"), bad),
        (change(native, field, None), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=item) for item in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, scalar, position, omitted, missing_position, both, untrusted = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        scalar.outcome == "wrong"
        and "4 output words differ. The first, word 32" in scalar.detail
    )
    assert position.outcome == "wrong" and "The first, word 16" in position.detail
    for missing in (omitted, missing_position):
        assert missing.outcome == "wrong"
        assert execution.failure(missing.detail) == execution.REBOUND
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.parametrize("language", ["glsl", "wgsl", "spirv", "rust"])
def test_invariant_position_needs_the_vertex_position_anchor(language):
    row = _row(language, "invariant-position")
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert not execution.executable(replace(row, reference="glsl"))
    for group in ("", "BuiltIn.Position", "Decoration.Invariant BuiltIn.PointSize"):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, group=group))
        )
    for target in ("slang", "hlsl", "metal"):
        assert not execution.executable(replace(row, direction=PAIR, into=target))


@pytest.mark.parametrize("block", [False, True])
def test_only_the_written_position_can_be_invariant(block):
    if block:
        module = _BLOCK + "%29 = OpConstant %9 0\n"
        attribute = "OpMemberDecorate %8 0 Invariant\n"
        other = "OpMemberDecorate %8 1 Invariant\n"
        pointer = "%22 = OpAccessChain %21 %3 %29\n"
        target = "%22"
    else:
        module = _PLAIN
        attribute = "OpDecorate %3 Invariant\n"
        other = "OpDecorate %2 Invariant\n"
        pointer = ""
        target = "%3"
    store = f"OpStore {target} %20\n"
    code = (
        module
        + attribute
        + (
            "%20 = OpConstantNull %5\n"
            "%21 = OpTypePointer Output %5\n"
            "%1 = OpFunction %23 None %24\n"
            "%25 = OpLabel\n"
        )
        + pointer
        + store
        + "OpReturn\nOpFunctionEnd\n"
    )
    name = "invariant-position"
    assert vulkan_vertices.entry(code, name, "glsl") == (
        "draw",
        4 if block else 0,
        False,
    )
    for bad in (
        code.replace(attribute, ""),
        code.replace(attribute, other),
        code + attribute,
        code + other,
        code.replace(store, ""),
        code.replace("OpConstantNull", "OpUndef"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_vertices.entry(bad, name, "glsl")
    with pytest.raises(InterfaceChanged):
        vulkan_vertices.entry(code, "vertex", "glsl")
