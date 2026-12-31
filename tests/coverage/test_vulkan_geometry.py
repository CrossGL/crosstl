"""Only geometry shaders that emit one point per invocation can use the fixed readback."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance import vulkan_geometry as fixture
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    probes,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
    vulkan_geometry,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize("name", vulkan_geometry.TOPOLOGIES)
@pytest.mark.parametrize("language", ["glsl", "hlsl", "rust", "slang", "spirv"])
def test_only_single_point_geometry_templates_are_selected(language, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert feature.target == (rustgpu.GEOMETRY_CORE if language == "rust" else "")
    assert vulkan_geometry.TOPOLOGIES[name] in fixture.TOPOLOGIES
    if language == "rust":
        count = 2 if name == vulkan_geometry.INSTANCED else 1
        assert f"invocations = {count}" in probes.build(feature, "rust").source
    for change in (
        dict(stage="fragment"),
        dict(category="compute"),
        dict(target="vulkan"),
        dict(language="wgsl"),
        dict(name="geometry-output-line-strip"),
        dict(name="geometry-output-triangle-strip"),
        dict(name="geometry-streams"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    partner = "rust" if language != "rust" else "spirv"
    profile = rustgpu.GEOMETRY_CORE if partner == "rust" else ""
    pair = replace(row, direction=PAIR, into=partner, partner_target=profile)
    assert vulkan_draws.accepts(pair)
    assert not vulkan_draws.accepts(
        replace(pair, partner_target=rustgpu.FRAGMENT_PRIMITIVE)
    )
    assert not vulkan_draws.accepts(replace(pair, into="wgsl", partner_target=""))
    assert not vulkan_draws.accepts(replace(pair, reference="glsl"))


_MODULE = """OpCapability Geometry
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %1 "draw" %2 %3
OpExecutionMode %1 Invocations 1
OpExecutionMode %1 InputLinesAdjacency
OpExecutionMode %1 OutputVertices 1
OpExecutionMode %1 OutputPoints
OpDecorate %2 Location 0
OpDecorate %3 BuiltIn Position
%4 = OpTypeFloat 32
%5 = OpTypeVector %4 4
%6 = OpTypeInt 32 0
%7 = OpConstant %6 4
%8 = OpTypeArray %5 %7
%9 = OpTypePointer Input %8
%10 = OpTypePointer Output %5
%11 = OpTypeVoid
%12 = OpTypeFunction %11
%13 = OpConstantNull %5
%2 = OpVariable %9 Input
%3 = OpVariable %10 Output
%1 = OpFunction %11 None %12
%14 = OpLabel
OpStore %3 %13
OpEmitVertex
OpEndPrimitive
OpReturn
OpFunctionEnd
"""
_NAME = "geometry-input-lines-adjacency"


@pytest.mark.parametrize(
    "before, after",
    [
        ("Geometry %1", "Vertex %1"),
        ("Invocations 1", "Invocations 2"),
        ("OpExecutionMode %1 Invocations 1", ""),
        ("InputLinesAdjacency", "InputLines"),
        ("OutputVertices 1", "OutputVertices 2"),
        ("OutputPoints", "OutputLineStrip"),
        ("Location 0", "Location 1"),
        ("BuiltIn Position", "BuiltIn PointSize"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpConstant %6 4", "OpConstant %6 2"),
        ("OpStore %3 %13", ""),
        ("OpStore %3 %13\nOpEmitVertex", "OpEmitVertex\nOpStore %3 %13"),
        ("OpConstantNull", "OpUndef"),
        ("OpEmitVertex", ""),
        ("OpEmitVertex", "OpEmitVertex\nOpEmitVertex"),
    ],
)
def test_require_the_right_layout_and_one_position_before_emission(before, after):
    assert vulkan_geometry.entry(_MODULE, _NAME, "glsl") == "draw"
    with pytest.raises(InterfaceChanged):
        vulkan_geometry.entry(_MODULE.replace(before, after), _NAME, "glsl")


_INSTANCED = (
    _MODULE.replace('"draw" %2 %3', '"draw" %2 %3 %id')
    .replace("Invocations 1", "Invocations 2")
    .replace("InputLinesAdjacency", "InputPoints")
    .replace("OpConstant %6 4", "OpConstant %6 1")
    .replace("OpDecorate %2", "OpDecorate %id BuiltIn InvocationId\nOpDecorate %2")
    .replace(
        "%2 = OpVariable",
        "%idptr = OpTypePointer Input %6\n%id = OpVariable %idptr Input\n"
        "%element = OpTypePointer Input %5\n%zero = OpConstant %6 0\n%2 = OpVariable",
    )
    .replace(
        "OpStore %3 %13",
        "%i = OpLoad %6 %id\n%ptr = OpAccessChain %element %2 %zero\n"
        "%position = OpLoad %5 %ptr\nOpStore %3 %position",
    )
)


@pytest.mark.parametrize(
    "before, after",
    [
        ("Invocations 2", "Invocations 1"),
        ("Invocations 2", "Invocations 3"),
        ("Invocations 2", "Invocations 4"),
        ("BuiltIn InvocationId", "BuiltIn PrimitiveId"),
        ("OpTypePointer Input %6", "OpTypePointer Input %4"),
        ("OpDecorate %id BuiltIn InvocationId", ""),
        ("OutputVertices 1", "OutputVertices 2"),
        ("OpEmitVertex", ""),
    ],
)
def test_invocation_count_and_id_must_match_the_blended_reader(before, after):
    name = vulkan_geometry.INSTANCED
    assert vulkan_geometry.entry(_INSTANCED, name, "glsl") == "draw"
    assert before in _INSTANCED
    with pytest.raises(InterfaceChanged):
        vulkan_geometry.entry(_INSTANCED.replace(before, after), name, "glsl")


def test_wrapped_geometry_point_accepts_first_record_and_first_member():
    # DXC represents point GeometryInput[1] as a local array of records.
    vulkan_geometry._check_instanced_access(
        {
            "%zero": ("OpConstant", ["%uint", "0"]),
            "%ptr": ("OpAccessChain", ["%vector", "%points", "%zero", "%zero"]),
        }
    )


@pytest.mark.parametrize(
    "index", ["%i", "%7", "%zero %7", "%i %zero", "%zero %i", "%zero %zero %zero"]
)
def test_both_geometry_invocations_read_the_one_input_point(index):
    source = _INSTANCED.replace("%2 %zero", "%2 " + index)
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_geometry.entry(source, vulkan_geometry.INSTANCED, "glsl")


def test_only_an_unused_spirv_declaration_can_keep_an_extra_point_size():
    unused = _MODULE.replace(
        "%1 = OpFunction",
        """OpDecorate %40 BuiltIn PointSize
%39 = OpTypePointer Output %4
%40 = OpVariable %39 Output
%1 = OpFunction""",
    )
    assert vulkan_geometry.entry(unused, _NAME, "spirv") == "draw"
    for active in (
        unused.replace('"draw" %2 %3', '"draw" %2 %3 %40'),
        unused.replace("OpEmitVertex", "OpStore %40 %13\nOpEmitVertex"),
        unused.replace("OpEmitVertex", "%18 = OpLoad %4 %40\nOpEmitVertex"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_geometry.entry(active, _NAME, "spirv")
    with pytest.raises(InterfaceChanged):
        vulkan_geometry.entry(unused, _NAME, "glsl")


def test_an_indirect_geometry_write_is_not_measured():
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_geometry.entry(
            _MODULE.replace("OpStore", "OpBranch %15\n%15 = OpLabel\nOpStore"),
            _NAME,
            "glsl",
        )


def test_no_extra_geometry_capabilities():
    assert vulkan_draws._supported_module(_MODULE, "", _NAME)
    assert not vulkan_draws._supported_module(
        _MODULE + "OpCapability GeometryPointSize\n", "", _NAME
    )
    assert not vulkan_draws._supported_module(_MODULE, rustgpu.GEOMETRY_CORE, _NAME)
    assert not vulkan_draws._supported_module(_MODULE, "", "fragment")


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize(
    "origin, semantic", [("glsl", "TEXCOORD1"), ("hlsl", "POSITION1")]
)
def test_single_array_semantics_cannot_move_and_be_renumbered(
    tmp_path, language, origin, semantic
):
    module, result = vulkan_draws._module(
        tmp_path,
        language,
        f"lineadj float4 corner[4] : {semantic}",
        _NAME,
        0,
        "",
        origin,
    )
    assert module is None and result["outcome"] == "interface-changed"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
@pytest.mark.parametrize(
    "name,before,after",
    [
        ("geometry", "* 2.0", "* 3.0"),
        ("geometry-invocations", "gl_InvocationID + 1", "2 - gl_InvocationID"),
        ("geometry-input-lines", "[1]", "[0]"),
        ("geometry-input-triangles", "[2]", "[1]"),
        ("geometry-input-lines-adjacency", "[3]", "[0]"),
        ("geometry-input-triangles-adjacency", "[5]", "[4]"),
    ],
)
def test_geometry_positions_match_a_verified_reference(name, before, after):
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
    controls = [
        (source, bad),
        (source.replace(before, after), bad),
        (source, translated.replace("location = 0", "location = 1")),
        (source.replace("location = 0", "location = 1"), translated),
        (
            source,
            translated.replace("EmitVertex();", "gl_PointSize = 2.0; EmitVertex();"),
        ),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, both, rebound, untrusted, unsupported = checked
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
    assert not unsupported.runtime and unsupported.unrun


def _dxc_wrapper():
    # DXC passes one pointer to the entry's identifier and another to its
    # converted scale. The conversion's second branch only runs for ID one.
    return (
        _INSTANCED.replace(
            "%1 = OpFunction",
            """%uintptr = OpTypePointer Function %6
%drawfn = OpTypeFunction %11 %uintptr
%convertfn = OpTypeFunction %4 %uintptr
%bool = OpTypeBool
%two = OpConstant %6 2
%first = OpConstant %4 1
%second = OpConstant %4 2
%1 = OpFunction %11 None %12
%main = OpLabel
%arg = OpVariable %uintptr Function
%idvalue = OpLoad %6 %id
OpStore %arg %idvalue
%execute = OpFunctionCall %11 %draw %arg
OpReturn
OpFunctionEnd
%draw = OpFunction""",
        )
        .replace(
            "%11 None %12\n%14 = OpLabel\n%i = OpLoad %6 %id",
            """%11 None %drawfn
%index = OpFunctionParameter %uintptr
%14 = OpLabel
%local = OpVariable %uintptr Function
%i = OpLoad %6 %index
%scale = OpIAdd %6 %i %7
OpStore %local %scale
%factor = OpFunctionCall %4 %convert %local""",
        )
        .replace(
            "OpStore %3 %position",
            "%scaled = OpVectorTimesScalar %5 %position %factor\nOpStore %3 %scaled",
        )
        + """%convert = OpFunction %4 None %convertfn
%value = OpFunctionParameter %uintptr
%start = OpLabel
%copy = OpLoad %6 %value
%test = OpIEqual %bool %copy %two
OpSelectionMerge %end None
OpBranchConditional %test %late %end
%late = OpLabel
OpReturnValue %second
%end = OpLabel
OpReturnValue %first
OpFunctionEnd
"""
    )


def test_only_dxc_can_use_the_bounded_geometry_scale_helper():
    entry = vulkan_geometry.entry
    name = vulkan_geometry.INSTANCED
    assert entry(_dxc_wrapper(), name, "hlsl") == "draw"
    # A wrong finite scale must still reach the image comparison.
    assert (
        entry(
            _dxc_wrapper().replace("OpConstant %4 2", "OpConstant %4 1"), name, "hlsl"
        )
        == "draw"
    )
    with pytest.raises(vulkan_vertices.IndirectOutput):
        entry(_dxc_wrapper(), name, "spirv")


@pytest.mark.parametrize(
    "before,after",
    [
        ("OpIAdd %6 %i %7", "OpIAdd %6 %i %two"),
        ("OpStore %arg %idvalue", "OpStore %arg %zero"),
        (
            "OpStore %local %scale",
            "%alias = OpCopyObject %uintptr %local\nOpStore %alias %scale",
        ),
        ("OpStore %local %scale", "OpStore %local %scale\nOpStore %index %i"),
        ("OpStore %local %scale", "OpStore %local %scale\nOpStore %local %i"),
        ("%convert %local", "%convert %index"),
        ("OpLoad %6 %value", "OpLoad %6 %id"),
        ("OpReturnValue %second", "OpStore %value %two\nOpReturnValue %second"),
        ("OpReturnValue %first", "OpEmitVertex\nOpReturnValue %first"),
        ("OpReturnValue %second", "OpBranch %start"),
        ("OpReturnValue %second", "%bad = OpUndef %4\nOpReturnValue %bad"),
        (
            "OpReturnValue %first",
            "%recurse = OpFunctionCall %11 %1\nOpReturnValue %first",
        ),
        (
            "OpStore %3 %scaled",
            "%again = OpFunctionCall %4 %convert %local\nOpStore %3 %scaled",
        ),
    ],
)
def test_unproved_geometry_scale_or_branch_is_unmeasured(before, after):
    source = _dxc_wrapper()
    assert before in source
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_geometry.entry(
            source.replace(before, after), vulkan_geometry.INSTANCED, "hlsl"
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
def test_unoptimized_dxc_scales_both_geometry_invocations():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("hlsl") or not validators.available("spirv"):
        pytest.skip("requires DXC and SPIR-V validation")
    row = runner.run_input(construct_feature("hlsl", vulkan_geometry.INSTANCED), "hlsl")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources
    exponent = "exponent + 127u"
    assert exponent in translated and "id + 1" in translated
    controls = [
        (source, translated.replace(exponent, "exponent + 128u")),
        (source, translated.replace("id + 1", "id + 2")),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, unproven = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not unproven.runtime and "unavailable" in unproven.unrun
