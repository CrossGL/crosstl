"""Keep real mesh draws separate from task dispatches and unsafe outputs."""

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
    vulkan_draws,
    vulkan_mesh,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize("language", ["glsl", "hlsl", "slang", "rust", "spirv"])
@pytest.mark.parametrize("name", vulkan_mesh.PROBES)
def test_only_the_single_triangle_templates_are_drawn(name, language):
    feature = construct_feature(language, name)
    row = Result(feature, "output", "supported", sources=("original", "generated"))
    assert execution.executable(row) and execution.executable(
        replace(row, direction="input")
    )
    assert feature.target == (rustgpu.MESH_CORE if language == "rust" else "")
    for change in (
        dict(stage="task"),
        dict(category="compute"),
        dict(name="mesh-cull-primitive"),
        dict(name="mesh-task-payload"),
        dict(name="mesh-local-invocation-index"),
        dict(name="mesh-output-lines"),
        dict(language="wgsl"),
        dict(target="vulkan1.2"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    partner = "rust" if language != "rust" else "glsl"
    profile = rustgpu.MESH_CORE if partner == "rust" else ""
    pair = replace(row, direction=PAIR, into=partner, partner_target=profile)
    assert vulkan_draws.accepts(pair)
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


def _workgroup():
    # Keep only the two mandatory mesh outputs and one WorkgroupId input.
    base = "\n".join(
        line
        for line in _MODULE.splitlines()
        if line.startswith("OpEntryPoint")
        or ("%col" not in line and "%c = " not in line)
    )
    return (
        base.replace("%indices %color", "%indices %group")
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
    if name == _COLOR:
        before = "color[0] " + before
        after = "color[0] " + after
    assert before in source and before in translated
    bad = translated.replace(before, after)
    unsafe = translated.replace("uvec3(0, 1, 2)", "uvec3(0, 1, 3)")
    assert unsafe != translated
    jobs = [
        (source, bad),
        (source.replace(before, after), bad),
        (source, unsafe),
    ]
    if name == _COLOR:
        jobs.extend(
            [
                (source, translated.replace("location = 13", "location = 0")),
                (source.replace("location = 0", "location = 13"), translated),
            ]
        )
    routing = name in ("mesh-layer", "mesh-viewport-index")
    if name == "mesh-workgroup-id":
        for replacement in ("0u", "1u"):
            jobs.append((source, translated.replace(before, replacement)))
    if routing:
        for index in (-1, 2):
            invalid = translated.replace(before, before[:-1] + str(index))
            jobs.append((source, invalid))
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in jobs)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, both, unsafe, *extra = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not unsafe.runtime and "supplied vertices" in unsafe.unrun
    if name == "mesh-workgroup-id":
        for constant in extra:
            assert constant.outcome == "wrong"
            assert execution.failure(constant.detail) == execution.DIVERGED
    if routing:
        for unbounded in extra:
            assert (
                not unbounded.runtime
                and "available layer or viewport" in unbounded.unrun
            )
    if name == _COLOR:
        rebound, untrusted = extra
        assert (
            rebound.outcome == "wrong"
            and execution.failure(rebound.detail) == execution.REBOUND
        )
        assert not untrusted.runtime and "interface-changed" in untrusted.unrun
