"""Require a compatible mesh pipeline and bounded outputs before drawing."""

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
    rustgpu,
    validators,
    vulkan_draws,
    vulkan_mesh,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize("language", ["glsl", "hlsl", "slang", "rust", "spirv"])
@pytest.mark.parametrize("name", vulkan_mesh.PROBES)
def test_only_the_single_primitive_templates_are_drawn(name, language):
    if name == "mesh-output-points" and language == "hlsl":
        # There is no point topology in the DirectX mesh profile.
        feature = replace(construct_feature("glsl", name), language=language)
        absent = Result(feature, "output", "supported", sources=("a", "b"))
        assert not vulkan_draws.accepts(absent)
        return
    feature = construct_feature(language, name)
    row = Result(feature, "output", "supported", sources=("original", "generated"))
    assert execution.executable(row) and execution.executable(
        replace(row, direction="input")
    )
    profile = rustgpu.MESH_PROFILES[name]
    assert feature.target == (profile if language == "rust" else "")
    for change in (
        dict(stage="task"),
        dict(category="compute"),
        dict(name="mesh-cull-distance"),
        dict(name="task-payload-array"),
        dict(name="mesh-local-invocation-id"),
        dict(language="wgsl"),
        dict(target="vulkan1.2"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    partner = "rust" if language != "rust" else "glsl"
    pair = replace(
        row,
        direction=PAIR,
        into=partner,
        partner_target=profile if partner == "rust" else "",
    )
    assert vulkan_draws.accepts(pair)
    if name == "mesh-output-points":
        assert not vulkan_draws.accepts(replace(pair, into="hlsl", partner_target=""))
    if partner == "rust":
        swapped = (
            rustgpu.MESH_CORE
            if profile == rustgpu.MESH_POINTS_LINES
            else rustgpu.MESH_POINTS_LINES
        )
        assert not vulkan_draws.accepts(replace(pair, partner_target=swapped))
    assert not vulkan_draws.accepts(replace(pair, partner_target=rustgpu.GEOMETRY_CORE))
    assert not vulkan_draws.accepts(replace(pair, into="wgsl", partner_target=""))


_COLOR = "mesh-per-primitive-output"


@pytest.mark.parametrize("language", ["glsl", "rust", "spirv"])
def test_the_expected_location_depends_on_the_source_contract(language):
    for origin in ("hlsl", "slang", "crossgl"):
        assert vulkan_mesh.location(_COLOR, origin, language) == 13
    for origin in ("glsl", "spirv", "rust"):
        assert vulkan_mesh.location(_COLOR, origin, language) == 0
    assert vulkan_mesh.location("mesh", "crossgl", language) == 0


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize(
    "origin,semantic", [("crossgl", "COLOR0"), ("rust", "TEXCOORD0")]
)
def test_renumbering_a_semantic_cannot_pass_on_the_spirv_location_alone(
    tmp_path, language, origin, semantic
):
    code = "float4 position: SV_Position; float4 color : " + semantic + ";"
    assert vulkan_mesh.semantics(code, _COLOR, origin)
    assert vulkan_mesh.location(_COLOR, origin, language) == 0
    module, info = vulkan_draws._module(
        tmp_path,
        language,
        code.replace(semantic, semantic[:-1] + "1"),
        _COLOR,
        0,
        "",
        origin,
    )
    assert module is None and info["outcome"] == "interface-changed"


_MODULE = """OpCapability MeshShadingEXT
OpExtension "SPV_EXT_mesh_shader"
OpEntryPoint MeshEXT %main "probe" %vertices %indices %color
OpExecutionMode %main LocalSize 1 1 1
OpExecutionMode %main OutputTrianglesEXT
OpExecutionMode %main OutputVertices 3
OpExecutionMode %main OutputPrimitivesEXT 1
OpDecorate %vertices BuiltIn Position
OpDecorate %indices BuiltIn PrimitiveTriangleIndicesEXT
OpDecorate %color PerPrimitiveEXT
OpDecorate %color Location 0
OpDecorate %size BuiltIn WorkgroupSize
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
%f = OpConstant %float 1
%vec = OpTypeVector %float 4
%tri = OpTypeVector %uint 3
%size = OpConstantComposite %tri %one %one %one
%value = OpConstantComposite %vec %f %f %f %f
%order = OpConstantComposite %tri %zero %one %two
%positions = OpTypeArray %vec %three
%triangles = OpTypeArray %tri %one
%colors = OpTypeArray %vec %one
%p = OpTypePointer Output %positions
%i = OpTypePointer Output %triangles
%c = OpTypePointer Output %colors
%out = OpTypePointer Output %vec
%ord = OpTypePointer Output %tri
%vertices = OpVariable %p Output
%indices = OpVariable %i Output
%color = OpVariable %c Output
%main = OpFunction %void None %fn
%start = OpLabel
OpSetMeshOutputsEXT %three %one
%v0 = OpAccessChain %out %vertices %zero
OpStore %v0 %value
%v1 = OpAccessChain %out %vertices %one
OpStore %v1 %value
%v2 = OpAccessChain %out %vertices %two
OpStore %v2 %value
%idx = OpAccessChain %ord %indices %zero
OpStore %idx %order
%col = OpAccessChain %out %color %zero
OpStore %col %value
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "name,builtin", [("mesh-layer", "Layer"), ("mesh-viewport-index", "ViewportIndex")]
)
def test_only_constants_selecting_host_destinations_are_drawable(name, builtin):
    base = (
        _MODULE.replace("Location 0", "BuiltIn " + builtin)
        .replace("%colors = OpTypeArray %vec", "%colors = OpTypeArray %uint")
        .replace(
            "%out = OpTypePointer",
            "%uintptr = OpTypePointer Output %uint\n%out = OpTypePointer",
        )
        .replace("%col = OpAccessChain %out", "%col = OpAccessChain %uintptr")
    )
    for index in ("%zero", "%one"):
        text = base.replace("OpStore %col %value", "OpStore %col " + index)
        assert vulkan_mesh.entry(text, name, 0) == "probe"
    with pytest.raises(
        vulkan_vertices.IndirectOutput, match="available layer or viewport"
    ):
        vulkan_mesh.entry(
            base.replace("OpStore %col %value", "OpStore %col %two"), name, 0
        )
    with pytest.raises(InterfaceChanged):
        vulkan_mesh.entry(
            base.replace("OpDecorate %color PerPrimitiveEXT", ""), name, 0
        )


def _geometry():
    # Keep only the two mandatory mesh outputs.
    return "\n".join(
        line.replace("%indices %color", "%indices")
        for line in _MODULE.splitlines()
        if line.startswith("OpEntryPoint")
        or ("%col" not in line and "%c = " not in line)
    )


def _workgroup():
    return (
        _geometry()
        .replace("%indices\n", "%indices %group\n", 1)
        .replace(
            "OpDecorate %size",
            "OpDecorate %group BuiltIn WorkgroupId\nOpDecorate %size",
        )
        .replace(
            "%main =",
            "%ip = OpTypePointer Input %tri\n%group = OpVariable %ip Input\n%main =",
        )
        .replace(
            "OpStore %v1 %value",
            """%vector = OpLoad %tri %group
%lane = OpCompositeExtract %uint %vector 0
%x = OpConvertUToF %float %lane
%position = OpCompositeConstruct %vec %x %f %f %f
OpStore %v1 %position""",
        )
    )


def _culling():
    return (
        _MODULE.replace(
            "OpDecorate %color Location 0", "OpDecorate %color BuiltIn CullPrimitiveEXT"
        )
        .replace(
            "%colors = OpTypeArray %vec",
            "%bool = OpTypeBool\n%hide = OpConstantTrue %bool\n%colors = OpTypeArray %bool",
        )
        .replace(
            "%out = OpTypePointer",
            "%flag = OpTypePointer Output %bool\n%out = OpTypePointer",
        )
        .replace("%col = OpAccessChain %out", "%col = OpAccessChain %flag")
        .replace("OpStore %col %value", "OpStore %col %hide")
        .replace(
            "%positions =",
            """%z = OpConstant %float 0
%origin = OpConstantComposite %vec %z %z %z %f
%right = OpConstantComposite %vec %f %z %z %f
%top = OpConstantComposite %vec %z %f %z %f
%positions =""",
        )
        .replace("%v0 %value", "%v0 %origin")
        .replace("%v1 %value", "%v1 %right")
        .replace("%v2 %value", "%v2 %top")
    )


@pytest.mark.parametrize("literal", ["OpConstantTrue", "OpConstantFalse"])
def test_culling_proves_the_same_geometry_even_when_nothing_is_visible(literal):
    text = _culling().replace("OpConstantTrue", literal)
    assert vulkan_mesh.entry(text, vulkan_mesh.CULL, 0) == "probe"
    for expected, changed in [
        (literal, "OpSpecConstantTrue"),
        ("%v1 %right", "%v1 %origin"),
        ("%zero %one %two", "%zero %two %one"),
        ("OpStore %col %hide", ""),
        ("OpStore %v0 %origin", ""),
    ]:
        assert expected in text
        with pytest.raises(vulkan_vertices.IndirectOutput):
            vulkan_mesh.entry(text.replace(expected, changed), vulkan_mesh.CULL, 0)
    with pytest.raises(InterfaceChanged):
        vulkan_mesh.entry(
            text.replace("OpTypeBool", "OpTypeInt 32 0"), vulkan_mesh.CULL, 0
        )


@pytest.mark.parametrize("direction", ["input", "output", PAIR])
def test_cull_control_translates_fresh_source_without_changing_the_original(
    monkeypatch, direction
):
    feature = construct_feature("glsl", vulkan_mesh.CULL)
    into = "hlsl" if direction == PAIR else ""
    result = Result(feature, direction, "supported", into=into)
    targets = []

    def translate(source, suffix, backend, *args, **kwargs):
        assert " = false;" in source
        targets.append(backend)
        return source + "// control"

    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(True, "")
    )

    def build():
        if direction == PAIR:
            return runner._graphics_sources(result, "original", "unchanged")
        accepted = validators.Verdict(True)
        return runner._with_sources(result, "original", "unchanged", accepted, accepted)

    checked = build()
    assert checked.sources == ("original", "unchanged")
    assert checked.visible_mesh[1].endswith("// control")
    assert (
        targets
        == {"input": ["cgl", "opengl"], "output": ["opengl"], PAIR: ["directx"]}[
            direction
        ]
    )
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(False, "rejected")
    )
    absent = build()
    assert absent.outcome == "supported" and not absent.sources and not absent.runtime
    assert "invalid native visible triangle" in absent.unrun

    timeout = validators.Verdict(False, "interrupted", timed_out=True)
    monkeypatch.setattr(runner, "_validated", lambda *args: timeout)
    unavailable = build()
    assert unavailable.outcome == "supported" and not unavailable.sources
    assert "could not verify native visible triangle" in unavailable.unrun
    assert not unavailable.runtime and not unavailable.visible_mesh

    verdicts = iter((validators.Verdict(True), timeout))
    monkeypatch.setattr(runner, "_validated", lambda *args: next(verdicts))
    failed = build()
    assert failed.outcome == "wrong" and not failed.runtime
    assert failed.validation_timeout == validators.TOOLS[into or feature.language]
    assert "visible triangle draw: interrupted" in failed.detail


def _payload():
    return (
        _workgroup()
        .replace("OpDecorate %group BuiltIn WorkgroupId", "")
        .replace(
            "%ip = OpTypePointer Input %tri",
            "%payload = OpTypeStruct %uint\n%ip = OpTypePointer TaskPayloadWorkgroupEXT %payload",
        )
        .replace("OpVariable %ip Input", "OpVariable %ip TaskPayloadWorkgroupEXT")
        .replace("OpLoad %tri %group", "OpLoad %payload %group")
    )


def test_payload_requires_the_same_struct_on_both_stages():
    text = _payload()
    name = "mesh-task-payload"
    assert vulkan_mesh.entry(text, name, 0) == "probe"
    with pytest.raises(InterfaceChanged):
        vulkan_mesh.entry(text, "mesh", 0)
    for invalid in (
        _geometry(),
        _workgroup(),
        text.replace("OpTypeStruct %uint", "OpTypeStruct %float"),
        text.replace("OpTypeStruct %uint", "OpTypeStruct %uint %uint"),
        text.replace(
            "TaskPayloadWorkgroupEXT %payload", "TaskPayloadWorkgroupEXT %uint"
        ),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_mesh.entry(invalid, name, 0)


@pytest.mark.parametrize(
    "original,mutation",
    [
        ("%vector 0", "%vector 1"),
        ("%group\n%lane", "%group\nOpStore %group %vector\n%lane"),
        ("%group\n%lane", "%group\n%extra = OpAccessChain %ip %group %one\n%lane"),
        ("%vertices %one", "%vertices %lane"),
        ("OpSetMeshOutputsEXT %three", "OpSetMeshOutputsEXT %lane"),
    ],
)
def test_payload_is_read_only_and_cannot_control_dispatch_or_indices(
    original, mutation
):
    text = _payload()
    assert original in text
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_mesh.entry(text.replace(original, mutation), "mesh-task-payload", 0)


def test_rust_line_reference_copies_both_endpoints_together():
    feature = construct_feature("rust", "mesh-output-lines")
    source = probes.build(feature, "rust").source
    assert "let endpoints: UVec2 = UVec2::new(0, 1);" in source
    assert "OpStore {output} %line" in source
    assert "&mut indices[0]" in source
    points = construct_feature("rust", "mesh-output-points")
    assert "asm!" not in probes.build(points, "rust").source


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires a Vulkan mesh draw",
)
def test_rust_mesh_line_is_visible_before_scoring_the_translation():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("rust") or not validators.available("spirv"):
        pytest.skip("requires rust-gpu and SPIR-V tools")
    feature = construct_feature("rust", "mesh-output-lines")
    row = runner.run_input(feature, "rust")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources

    def shifted(text):
        suffix = ", 0.0, 0.0, 1.0)"
        assert text.count(suffix) == 2
        return text.replace(suffix, ", 0.5, 0.0, 1.0)")

    draws = [
        row,
        replace(row, sources=(source, shifted(translated))),
        replace(row, sources=(shifted(source), translated)),
    ]
    checked, devices = execution.run(draws, runtime.id, workers=1)
    assert devices == [runtime.id]
    good, wrong, failed = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not failed.runtime and "native probe diverged" in failed.unrun


def test_rust_mesh_payload_preserves_the_task_input_in_the_source():
    name = "mesh-task-payload"
    feature = construct_feature("rust", name)
    source = probes.build(feature, "rust").source
    assert "#[repr(C)]\npub struct Payload" in source
    assert "#[spirv(task_payload_workgroup_ext)] payload: &Payload" in source
    assert "positions[1] = Vec4::new(payload.value as f32," in source


def test_rust_mesh_payload_is_a_loaded_uint_record_without_a_host():
    if not lowering.can_lower("rust"):
        pytest.skip("requires rust-gpu and spirv-dis")
    name = "mesh-task-payload"
    feature = construct_feature("rust", name)
    source = probes.build(feature, "rust").source
    text, reason = vulkan_draws._lower("rust", source, feature.target, "mesh")
    assert text, reason
    # entry verifies that a conversion can only read this task record.
    assert vulkan_mesh.entry(text, name, 0, language="rust") == "main"
    _, _, definitions = vulkan_vertices._annotations(text)
    (coordinate,) = (
        key for key, (op, _) in definitions.items() if op == "OpConvertUToF"
    )
    assert any(
        op == "OpCompositeConstruct" and len(args) == 5 and args[1] == coordinate
        for op, args in definitions.values()
    )


def test_only_the_workgroup_draw_accepts_a_group_input():
    text = _workgroup()
    assert vulkan_mesh.entry(text, "mesh-workgroup-id", 0) == "probe"
    with pytest.raises(InterfaceChanged):
        vulkan_mesh.entry(text, "mesh", 0)
    for other in ("LocalInvocationId", "GlobalInvocationId", "NumWorkgroups"):
        with pytest.raises(InterfaceChanged):
            vulkan_mesh.entry(
                text.replace("WorkgroupId", other), "mesh-workgroup-id", 0
            )


@pytest.mark.parametrize(
    "before,after",
    [
        ("%vector 0", "%vector 3"),
        ("%group\n%lane", "%group\n%extra = OpAccessChain %ip %group %three\n%lane"),
        ("%group\n%lane", "%group\nOpStore %group %vector\n%lane"),
        ("%float %lane", "%float %one"),
        ("%vec %x %f", "%vec %f %x"),
        ("OpStore %v2 %value", "OpStore %v2 %position"),
        ("%vertices %one", "%vertices %lane"),
        ("OpSetMeshOutputsEXT %three", "OpSetMeshOutputsEXT %lane"),
    ],
)
def test_mesh_workgroup_draw_keeps_indices_and_other_coordinates_fixed(before, after):
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_mesh.entry(_workgroup().replace(before, after), "mesh-workgroup-id", 0)


@pytest.mark.parametrize("name", ["mesh-output-points", "mesh-output-lines"])
def test_triangle_modules_cannot_supply_point_or_line_results(name):
    with pytest.raises(vulkan_vertices.IndirectOutput, match="requested primitive"):
        vulkan_mesh.entry(_MODULE, name, 0)


def _split_line_indices():
    base = "\n".join(line for line in _geometry().splitlines() if "%v2" not in line)
    return (
        base.replace("OutputTrianglesEXT", "OutputLinesEXT")
        .replace("OutputVertices 3", "OutputVertices 2")
        .replace("PrimitiveTriangleIndicesEXT", "PrimitiveLineIndicesEXT")
        .replace("OpTypeArray %vec %three", "OpTypeArray %vec %two")
        .replace("OpSetMeshOutputsEXT %three", "OpSetMeshOutputsEXT %two")
        .replace(
            "%triangles = OpTypeArray %tri",
            "%pair = OpTypeVector %uint 2\n%triangles = OpTypeArray %pair",
        )
        .replace(
            "%ord = OpTypePointer Output %tri", "%ord = OpTypePointer Output %uint"
        )
        .replace(
            """%idx = OpAccessChain %ord %indices %zero
OpStore %idx %order""",
            """%startIndex = OpAccessChain %ord %indices %zero %zero
OpStore %startIndex %zero
%endIndex = OpAccessChain %ord %indices %zero %one
OpStore %endIndex %one""",
        )
    )


@pytest.mark.parametrize(
    "before,after",
    [
        ("OpStore %endIndex %one", ""),
        ("OpStore %endIndex %one", "OpStore %endIndex %two"),
        ("%indices %zero %one", "%indices %zero %two"),
        ("%indices %zero %one", "%indices %zero %zero"),
        ("%indices %zero %one", "%indices %zero"),
        ("%indices %zero %one", "%indices %one %zero"),
    ],
)
def test_both_line_indices_must_be_complete_and_in_range(before, after):
    text = _split_line_indices()
    assert vulkan_mesh.entry(text, "mesh-output-lines", 0, language="rust") == "probe"
    assert before in text
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_mesh.entry(
            text.replace(before, after), "mesh-output-lines", 0, language="rust"
        )


def test_one_supported_mesh_module():
    assert vulkan_mesh.entry(_MODULE, _COLOR, 0) == "probe"
    assert vulkan_draws._supported_module(_MODULE, "", _COLOR)
    for extension in ("OpCapability Int64", 'OpExtension "SPV_KHR_ray_tracing"'):
        assert not vulkan_draws._supported_module(_MODULE + extension, "", _COLOR)


@pytest.mark.parametrize(
    "before,after",
    [
        ("Location 0", "Location 1"),
        ("OpDecorate %color PerPrimitiveEXT", ""),
        (
            "%color = OpVariable %c Output",
            "%color = OpVariable %c TaskPayloadWorkgroupEXT",
        ),
        ("OpTypeArray %vec %three", "OpTypeArray %vec %two"),
        ("%main =", "%resource = OpVariable %i StorageBuffer\n%main ="),
    ],
)
def test_mesh_interface_changes_are_explicit(before, after):
    with pytest.raises(InterfaceChanged):
        vulkan_mesh.entry(_MODULE.replace(before, after), _COLOR, 0)


@pytest.mark.parametrize(
    "before,after",
    [
        ("LocalSize 1", "LocalSize 2"),
        ("%one %one %one", "%one %two %one"),
        ("OutputTrianglesEXT", "OutputLinesEXT"),
        ("OpSetMeshOutputsEXT %three", "OpSetMeshOutputsEXT %two"),
        ("OpSetMeshOutputsEXT %three %one", ""),
        ("OpStore %v1 %value", ""),
        ("OpStore %idx %order", ""),
        ("OpStore %col %value", ""),
        ("OpStore %v0 %value", "OpStore %v0 %value\nOpStore %v0 %value"),
        ("%zero %one %two", "%zero %one %three"),
        ("%vertices %two", "%vertices %three"),
        ("%vertices %one", "%vertices %one %zero"),
        ("OpConstant %uint 2", "OpSpecConstant %uint 2"),
        ("OpConstant %float 1", "OpUndef %float"),
        ("OpReturn", "OpBranch %elsewhere"),
        ("OpReturn", "OpReturn\n%elsewhere = OpLabel\nOpReturn"),
    ],
)
def test_uncertain_or_unsafe_mesh_shaders_are_never_submitted(before, after):
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_mesh.entry(_MODULE.replace(before, after), _COLOR, 0)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires a Vulkan mesh draw",
)
@pytest.mark.parametrize(
    "name,before,after",
    [
        ("mesh", "uvec3(0, 1, 2)", "uvec3(0, 2, 1)"),
        (_COLOR, "= vec4(1.0, 0.0, 0.0, 1.0);", "= vec4(1.0, 1.0, 0.0, 1.0);"),
        ("mesh-primitive-id", "gl_PrimitiveID = 7", "gl_PrimitiveID = 3"),
        ("mesh-layer", "gl_Layer = 1", "gl_Layer = 0"),
        ("mesh-viewport-index", "gl_ViewportIndex = 1", "gl_ViewportIndex = 0"),
        ("mesh-workgroup-id", "gl_WorkGroupID.x", "gl_WorkGroupID.y"),
        ("mesh-task-payload", "uvec3(0, 1, 2)", "uvec3(0, 2, 1)"),
        (vulkan_mesh.LOCAL, "& 1u", ">> 1u"),
        (vulkan_mesh.CULL, "gl_CullPrimitiveEXT = true", "gl_CullPrimitiveEXT = false"),
        ("mesh-output-points", ", 0.0, 0.0, 1.0)", ", 0.5, 0.0, 1.0)"),
        ("mesh-output-lines", ", 0.0, 0.0, 1.0)", ", 0.5, 0.0, 1.0)"),
    ],
)
def test_mesh_triangle_requires_verified_pixels(name, before, after):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources
    if name == vulkan_mesh.LOCAL:
        _check_indexed_mesh(row, runtime.id, before, after)
        return
    if name == _COLOR:
        before = "color[0] " + before
        after = "color[0] " + after
    assert before in source and before in translated
    bad = translated.replace(before, after)
    if name == "mesh-output-points":
        unsafe = translated.replace("IndicesEXT[0] = 0u;", "IndicesEXT[0] = 1u;")
    elif name == "mesh-output-lines":
        unsafe = translated.replace("uvec2(0, 1)", "uvec2(0, 2)")
    else:
        unsafe = translated.replace("uvec3(0, 1, 2)", "uvec3(0, 1, 3)")
    assert unsafe != translated
    jobs = [
        (source, bad),
        (source.replace(before, after), bad),
        (source, unsafe),
    ]
    if name == "mesh-task-payload":

        def collapsed(text):
            return text.replace("Payload payload;", "uint payload;").replace(
                "payload.value", "payload"
            )

        jobs.extend([(source, collapsed(translated)), (collapsed(source), translated)])
    if name == _COLOR:
        jobs.extend(
            [
                (source, translated.replace("location = 13", "location = 0")),
                (source.replace("location = 0", "location = 13"), translated),
            ]
        )
    routing = name in ("mesh-layer", "mesh-viewport-index")
    if name in ("mesh-output-points", "mesh-output-lines"):
        clipped = translated.replace(before, ", 2.0, 0.0, 1.0)")
        jobs.append((source, clipped))
    if name == "mesh-workgroup-id":
        for replacement in ("0u", "1u"):
            jobs.append((source, translated.replace(before, replacement)))
    if routing:
        for index in (-1, 2):
            invalid = translated.replace(before, before[:-1] + str(index))
            jobs.append((source, invalid))
    draws = [row, *(replace(row, sources=pair) for pair in jobs)]
    if name == vulkan_mesh.CULL:
        visible, control = row.visible_mesh
        assert after in visible and after in control
        removed = (
            translated.split("    SetMeshOutputsEXT")[0]
            + "    SetMeshOutputsEXT(0, 0);\n}\n"
        )
        flat = translated.replace("uvec3(0, 1, 2)", "uvec3(0, 1, 0)")
        draws.extend(
            [
                replace(row, visible_mesh=(visible, translated)),
                replace(row, visible_mesh=(source, translated)),
                replace(row, visible_mesh=()),
                replace(row, sources=(source, removed)),
                replace(row, sources=(source, flat)),
            ]
        )
    checked, devices = execution.run(draws, runtime.id, workers=1)
    assert devices == [runtime.id]
    good, wrong, both, unsafe, *extra = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not unsafe.runtime and "supplied vertices" in unsafe.unrun
    if name in ("mesh-output-points", "mesh-output-lines"):
        (clipped,) = extra
        assert not clipped.runtime and "inside the clip volume" in clipped.unrun
    if name == "mesh-workgroup-id":
        for constant in extra:
            assert constant.outcome == "wrong"
            assert execution.failure(constant.detail) == execution.DIVERGED
    if name == vulkan_mesh.CULL:
        hidden, blank, missing, removed, flat = extra
        assert (
            hidden.outcome == "wrong"
            and execution.failure(hidden.detail) == execution.DIVERGED
        )
        assert not blank.runtime and "native probe diverged" in blank.unrun
        assert not missing.runtime and "Missing visible mesh control" in missing.unrun
        assert (
            removed.outcome == "wrong"
            and execution.failure(removed.detail) == execution.REBOUND
        )
        assert not flat.runtime and "triangle indices" in flat.unrun
    if routing:
        for unbounded in extra:
            assert (
                not unbounded.runtime
                and "available layer or viewport" in unbounded.unrun
            )
    if name in (_COLOR, "mesh-task-payload"):
        rebound, untrusted = extra
        assert (
            rebound.outcome == "wrong"
            and execution.failure(rebound.detail) == execution.REBOUND
        )
        assert not untrusted.runtime and "interface-changed" in untrusted.unrun


def _check_indexed_mesh(row, runtime, before, after):
    source, target = row.sources
    native, visible = row.visible_mesh
    assert before not in source and before not in target
    assert before in native and before in visible
    # The new coordinates still read each lane. Projecting both axes onto
    # the high bit is safe but collapses the triangle to a line.
    bad = visible.replace(before, after)
    alias = target.replace("[gl_LocalInvocationIndex]", "[0]")
    hidden = target.replace("float(gl_LocalInvocationIndex)", "0.0")
    wrong_lane = target.replace("== 0u", "== 1u")
    assert len({target, bad, alias, hidden, wrong_lane, visible}) == 6
    checks, devices = execution.run(
        [
            row,
            replace(row, visible_mesh=(native, bad)),
            replace(row, visible_mesh=(native.replace(before, after), bad)),
            replace(row, visible_mesh=()),
            replace(row, sources=(source, alias)),
            replace(row, sources=(source, hidden)),
            replace(row, sources=(source, wrong_lane)),
        ],
        runtime,
        workers=1,
    )
    good, changed, both, missing, shared, flat, guard = checks
    assert (
        devices == [runtime] and good.runtime == runtime and good.outcome == "supported"
    )
    assert (
        changed.outcome == "wrong"
        and execution.failure(changed.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not missing.runtime and "Missing visible mesh control" in missing.unrun
    assert not shared.runtime and "own lane" in shared.unrun
    assert not flat.runtime and "original mesh lane position" in flat.unrun
    assert not guard.runtime and "invocation guard" in guard.unrun
