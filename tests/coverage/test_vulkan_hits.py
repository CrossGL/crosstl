"""Check each selected hit shader against fixed pipeline partners."""

import os
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    validators,
    vulkan_callables,
    vulkan_draws,
    vulkan_hits,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

LANGUAGES = ("glsl", "hlsl", "slang", "spirv")
NAMES = (vulkan_hits.REPORT, vulkan_hits.ATTRIBUTES)
RUNTIME = SimpleNamespace(id="vulkan-lavapipe", expect="llvmpipe")


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("name", NAMES)
def test_hit_checks_require_the_matching_stage_and_group(name, language):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for change in (
        dict(stage="miss"),
        dict(group=""),
        dict(language="rust"),
        dict(category="stage"),
        dict(extension="other"),
        dict(target="other"),
        dict(name=NAMES[1 - NAMES.index(name)]),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for into in (*LANGUAGES, "rust", "wgsl"):
        pair = replace(row, direction=PAIR, into=into)
        assert vulkan_draws.accepts(pair) == (into != language and into in LANGUAGES)
        assert not vulkan_draws.accepts(replace(pair, partner_target="other"))
        assert not vulkan_draws.accepts(replace(pair, reference="glsl"))


# SPIR-V 1.5 from the two GLSL probes with debug names and source records
# removed. These controls also run on hosts without compiler installations.
_REPORT = """\
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint IntersectionKHR %main "main" %attributes
%void = OpTypeVoid
%3 = OpTypeFunction %void
%float = OpTypeFloat 32
%v3float = OpTypeVector %float 3
%Attributes = OpTypeStruct %v3float
%_ptr_HitAttributeKHR_Attributes = OpTypePointer HitAttributeKHR %Attributes
%attributes = OpVariable %_ptr_HitAttributeKHR_Attributes HitAttributeKHR
%int = OpTypeInt 32 1
%int_0 = OpConstant %int 0
%float_0 = OpConstant %float 0
%float_1 = OpConstant %float 1
%15 = OpConstantComposite %v3float %float_0 %float_0 %float_1
%_ptr_HitAttributeKHR_v3float = OpTypePointer HitAttributeKHR %v3float
%uint = OpTypeInt 32 0
%uint_0 = OpConstant %uint 0
%bool = OpTypeBool
%main = OpFunction %void None %3
%5 = OpLabel
%17 = OpAccessChain %_ptr_HitAttributeKHR_v3float %attributes %int_0
OpStore %17 %15
%21 = OpReportIntersectionKHR %bool %float_1 %uint_0
OpReturn
OpFunctionEnd
"""

_ATTRIBUTES = """\
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint ClosestHitKHR %main "main" %payload %attributes
%void = OpTypeVoid
%3 = OpTypeFunction %void
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%Payload = OpTypeStruct %v4float
%_ptr_IncomingRayPayloadKHR_Payload = OpTypePointer IncomingRayPayloadKHR %Payload
%payload = OpVariable %_ptr_IncomingRayPayloadKHR_Payload IncomingRayPayloadKHR
%int = OpTypeInt 32 1
%int_0 = OpConstant %int 0
%v3float = OpTypeVector %float 3
%Attributes = OpTypeStruct %v3float
%_ptr_HitAttributeKHR_Attributes = OpTypePointer HitAttributeKHR %Attributes
%attributes = OpVariable %_ptr_HitAttributeKHR_Attributes HitAttributeKHR
%_ptr_HitAttributeKHR_v3float = OpTypePointer HitAttributeKHR %v3float
%float_1 = OpConstant %float 1
%_ptr_IncomingRayPayloadKHR_v4float = OpTypePointer IncomingRayPayloadKHR %v4float
%main = OpFunction %void None %3
%5 = OpLabel
%18 = OpAccessChain %_ptr_HitAttributeKHR_v3float %attributes %int_0
%19 = OpLoad %v3float %18
%21 = OpCompositeExtract %float %19 0
%22 = OpCompositeExtract %float %19 1
%23 = OpCompositeExtract %float %19 2
%24 = OpCompositeConstruct %v4float %21 %22 %23 %float_1
%26 = OpAccessChain %_ptr_IncomingRayPayloadKHR_v4float %payload %int_0
OpStore %26 %24
OpReturn
OpFunctionEnd
"""


def _bare_hit_attribute(program):
    return (
        program.replace(
            "OpTypePointer HitAttributeKHR %Attributes",
            "OpTypePointer HitAttributeKHR %v3float",
        )
        .replace(
            "%18 = OpAccessChain %_ptr_HitAttributeKHR_v3float %attributes %int_0", ""
        )
        .replace("OpLoad %v3float %18", "OpLoad %v3float %attributes")
    )


@pytest.mark.parametrize(
    "stage,model", [("any", "AnyHitKHR"), ("closest", "ClosestHitKHR")]
)
def test_triangle_attribute_requires_two_float_coordinates(stage, model):
    # Keep the payload and narrow only the hit attribute.
    wrong = _ATTRIBUTES.replace("ClosestHitKHR", model)
    triangle = (
        wrong.replace("OpTypeVector %float 3", "OpTypeVector %float 2")
        .replace("%23 = OpCompositeExtract %float %19 2", "")
        .replace("%21 %22 %23 %float_1", "%21 %22 %float_1 %float_1")
    )
    assert vulkan_hits.entry(triangle, stage) == "main"
    bare = _bare_hit_attribute(triangle)
    assert vulkan_hits.entry(bare, stage) == "main"
    for invalid in (
        bare.replace("OpTypeVector %float 2", "OpTypeVector %float 3"),
        bare.replace("OpTypeVector %float 2", "OpTypeVector %int 2"),
        triangle.replace("OpTypeStruct %v3float", "OpTypeStruct %v3float %float"),
    ):
        with pytest.raises(InterfaceChanged, match="HitAttributeKHR"):
            vulkan_hits.entry(invalid, stage)
    with pytest.raises(InterfaceChanged, match="IncomingRayPayloadKHR"):
        vulkan_hits.entry(
            bare.replace(
                "IncomingRayPayloadKHR %Payload", "IncomingRayPayloadKHR %v4float"
            ),
            stage,
        )
    with pytest.raises(InterfaceChanged, match="HitAttributeKHR"):
        vulkan_hits.entry(wrong, stage)
    with pytest.raises(InterfaceChanged, match="entry point"):
        vulkan_hits.entry(triangle, "closest" if stage == "any" else "any")


def test_procedural_hit_attribute_still_requires_a_struct():
    bare = _bare_hit_attribute(_ATTRIBUTES)
    with pytest.raises(InterfaceChanged, match="HitAttributeKHR"):
        vulkan_hits.entry(bare, "attributes")


@pytest.mark.parametrize(
    "old,new",
    [
        ("IntersectionKHR %main", "ClosestHitKHR %main"),
        ("OpTypeVector %float 3", "OpTypeVector %float 2"),
        ("OpTypeFloat 32", "OpTypeFloat 64"),
        ("GLSL450", "Vulkan"),
        ("OpMemoryModel", "OpCapability Float16\nOpMemoryModel"),
        ("OpMemoryModel", "OpDecorate %attributes Location 2\nOpMemoryModel"),
        ("HitAttributeKHR", "StorageBuffer"),
        ('"main" %attributes', '"main"'),
        ("OpStore %17 %15", ""),
        ("%attributes %int_0", "%attributes %float_1"),
        ("OpConstant %int 0", "OpConstant %int 1"),
        ("OpConstant %uint 0", "OpConstant %uint 128"),
        ("OpConstant %float 1", "OpConstant %float 4"),
        (
            "OpReturn",
            "%extra = OpReportIntersectionKHR %bool %float_1 %uint_0\nOpReturn",
        ),
        ("OpReturn", "OpStore %17 %15\nOpReturn"),
        ("OpReturn", "OpTraceRayKHR\nOpReturn"),
    ],
)
def test_report_requires_an_initialized_normal_and_one_bounded_hit(old, new):
    text = _REPORT
    assert old in text
    assert vulkan_hits.entry(text, "report") == "main"
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(text.replace(old, new), "report")


@pytest.mark.parametrize(
    "old,new",
    [
        ("IncomingRayPayloadKHR", "OutgoingRayPayloadKHR"),
        ("OpTypeVector %float 4", "OpTypeVector %float 3"),
        ("OpLoad %v3float %18", "OpUndef %v3float"),
        ("OpReturn", "OpStore %18 %19\nOpReturn"),
        ("OpReturn", "OpLoopMerge\nOpReturn"),
    ],
)
def test_closest_hit_requires_read_only_attributes_and_a_payload(old, new):
    text = _ATTRIBUTES
    assert old in text
    assert vulkan_hits.entry(text, "attributes") == "main"
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(text.replace(old, new), "attributes")


_KIND = (
    _ATTRIBUTES.replace(
        "%payload %attributes\n",
        "%payload %attributes %kind\nOpDecorate %kind BuiltIn HitKindKHR\n",
    )
    .replace(
        "%main = OpFunction",
        "%uint = OpTypeInt 32 0\n%input = OpTypePointer Input %uint\n"
        "%kind = OpVariable %input Input\n%base = OpConstant %uint 1065353216\n"
        "%main = OpFunction",
    )
    .replace(
        "%24 = OpCompositeConstruct %v4float %21 %22 %23 %float_1",
        "%k = OpLoad %uint %kind\n%bits = OpBitwiseOr %uint %k %base\n"
        "%word = OpBitcast %float %bits\n"
        "%24 = OpCompositeConstruct %v4float %21 %22 %23 %word",
    )
)


@pytest.mark.parametrize(
    "old,new",
    [
        ("BuiltIn HitKindKHR", "BuiltIn OtherIndex"),
        ("BuiltIn HitKindKHR", "BuiltIn HitKindKHR\nOpDecorate %kind Location 0"),
        ("%attributes %kind", "%attributes"),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        ("OpVariable %input Input", "OpVariable %input Input %base"),
        ("OpConstant %uint 1065353216", "OpConstant %uint 1065353344"),
        ("OpTypePointer Input %uint", "OpTypePointer Input %float"),
        ("OpBitwiseOr %uint %k %base", "OpBitwiseOr %uint %base %base"),
        ("OpBitcast %float %bits", "OpBitcast %float %base"),
        ("%21 %22 %23 %word", "%21 %22 %23 %float_1"),
        ("OpStore %26 %24", "OpStore %26 %24\nOpStore %26 %24"),
        ("OpStore %26 %24", "OpStore %attributes %24"),
    ],
)
@pytest.mark.parametrize(
    "stage,builtin",
    [
        ("kind", "HitKindKHR"),
        ("flags", "IncomingRayFlagsKHR"),
        ("custom-index", "InstanceCustomIndexKHR"),
        ("instance-index", "InstanceId"),
        ("geometry-index", "RayGeometryIndexKHR"),
        ("primitive-index", "PrimitiveId"),
    ],
)
def test_one_unsigned_builtin_must_reach_the_payload(stage, builtin, old, new):
    shader = _KIND.replace("HitKindKHR", builtin)
    old = old.replace("HitKindKHR", builtin)
    new = new.replace("HitKindKHR", builtin)
    other = "HitKindKHR" if builtin == "PrimitiveId" else "PrimitiveId"
    new = new.replace("OtherIndex", other)
    assert old != new
    assert vulkan_hits.entry(shader, stage) == "main"
    assert old in shader
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(shader.replace(old, new), stage)
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(shader, "attributes")


@pytest.mark.parametrize("stage,first,second", [("kind", 29, 98), ("flags", 17, 36)])
def test_unsigned_replies_agree_with_the_fixed_hit_and_miss_log(stage, first, second):
    for seed, value in ((0x41140000, first), (0xC0A00000, second)):
        reply = vulkan_hits.expected(stage, seed)
        assert reply[3] == 0x3F800000 | value
        assert reply[12 + 15] == value
        control = vulkan_hits.expected("attributes", seed)
        assert control[3] == 0x3F800000 and control[12 + 15] == 29
        assert (
            reply[:3] + reply[4:27] + reply[28:]
            == control[:3] + control[4:27] + control[28:]
        )


@pytest.mark.parametrize(
    "seed,custom,instance,geometry,primitive",
    [(0x41140000, 37, 1, 3, 5), (0xC0A00000, 82, 2, 4, 6)],
)
def test_hit_indices_select_different_fields_of_the_same_record(
    seed, custom, instance, geometry, primitive
):
    baseline = list(vulkan_hits.expected("attributes", seed))
    baseline[12 + 8 : 12 + 11] = custom, primitive, geometry
    baseline[12 + 15] = instance
    values = {
        "custom-index": custom,
        "instance-index": instance,
        "geometry-index": geometry,
        "primitive-index": primitive,
    }
    for stage, value in values.items():
        baseline[3] = 0x3F800000 | value
        assert list(vulkan_hits.expected(stage, seed)) == baseline


@pytest.mark.parametrize(
    "stage",
    (
        "report",
        "attributes",
        "kind",
        "custom-index",
        "instance-index",
        "geometry-index",
        "primitive-index",
    ),
)
def test_fixed_modules_are_distinct_and_one_failure_withholds_the_group(
    tmp_path, stage
):
    paths = []

    def compile_fixture(source, shader, environment):
        assert environment == "vulkan1.2"
        output = source.with_suffix(".spv")
        assert output not in paths
        paths.append(output)
        if len(paths) == 3:
            return None, "failed partner"
        return output, ""

    fixed, reason = vulkan_callables._fixtures(tmp_path, stage, compile_fixture)
    assert len(paths) == 3 and fixed is None and reason == "failed partner"


_DISTANCE = (
    _ATTRIBUTES.replace(
        "%payload %attributes\n",
        "%payload %attributes %distance\nOpDecorate %distance BuiltIn RayTmaxKHR\n",
    )
    .replace(
        "%main = OpFunction",
        "%input = OpTypePointer Input %float\n%distance = OpVariable %input Input\n"
        "%main = OpFunction",
    )
    .replace(
        "%24 = OpCompositeConstruct %v4float %21 %22 %23 %float_1",
        "%read = OpLoad %float %distance\n"
        "%24 = OpCompositeConstruct %v4float %21 %22 %23 %read",
    )
)


@pytest.mark.parametrize(
    "stage,builtin", [("current", "RayTmaxKHR"), ("minimum", "RayTminKHR")]
)
def test_distance_requires_the_matching_float_load_and_payload_write(stage, builtin):
    shader = _DISTANCE.replace("RayTmaxKHR", builtin)
    assert vulkan_hits.entry(shader, stage) == "main"
    for old, new in (
        (builtin, "RayTminKHR" if stage == "current" else "RayTmaxKHR"),
        (builtin, "HitKindKHR"),
        ("%attributes %distance", "%attributes"),
        ("OpVariable %input Input", "OpVariable %input Input %float_1"),
        ("OpTypePointer Input %float", "OpTypePointer Input %v4float"),
        ("%21 %22 %23 %read", "%21 %22 %23 %float_1"),
        ("OpStore %26 %24", "OpStore %26 %24\nOpStore %26 %24"),
    ):
        assert shader.count(old) == 1
        with pytest.raises(InterfaceChanged):
            vulkan_hits.entry(shader.replace(old, new), stage)


def test_saved_intervals_distinguish_the_ray_start_from_the_reported_hit():
    intervals = ((0x41140000, 0.375, 0.625), (0xC0A00000, 0.125, 1.375))
    for seed, minimum, current in intervals:
        assert 0 < minimum < 0.5 < current < 1.5 < 8
        times = struct.unpack("<2I", struct.pack("<2f", current, minimum))
        for i, stage in enumerate(("current", "minimum")):
            reply = vulkan_hits.expected(stage, seed)
            assert reply[3] == times[i]
            assert reply[26:28] == times


_VECTOR = (
    _DISTANCE.replace("RayTmaxKHR", "WorldRayOriginKHR")
    .replace("OpTypePointer Input %float", "OpTypePointer Input %v3float")
    .replace("OpLoad %float %distance", "OpLoad %v3float %distance")
    .replace("%21 %22 %23 %read", "%read %21")
)


@pytest.mark.parametrize(
    "stage,builtin,other",
    [
        ("origin", "WorldRayOriginKHR", "ObjectRayOriginKHR"),
        ("direction", "WorldRayDirectionKHR", "ObjectRayDirectionKHR"),
        ("object-origin", "ObjectRayOriginKHR", "WorldRayOriginKHR"),
        ("object-direction", "ObjectRayDirectionKHR", "WorldRayDirectionKHR"),
    ],
)
def test_ray_query_needs_the_matching_vector_in_the_returned_color(
    stage, builtin, other
):
    shader = _VECTOR.replace("WorldRayOriginKHR", builtin)
    assert vulkan_hits.entry(shader, stage) == "main"
    for old, new in (
        (builtin, other),
        ("%attributes %distance", "%attributes"),
        ("OpTypePointer Input %v3float", "OpTypePointer Input %v4float"),
        ("%read %21", "%19 %21"),
        ("OpStore %26 %24", "OpStore %26 %24\nOpStore %26 %24"),
    ):
        assert shader.count(old) == 1
        with pytest.raises(InterfaceChanged):
            vulkan_hits.entry(shader.replace(old, new), stage)


_GRID = (
    _VECTOR.replace("WorldRayOriginKHR", "LaunchIdKHR")
    .replace(
        "%input = OpTypePointer Input %v3float",
        "%uint = OpTypeInt 32 0\n%v3uint = OpTypeVector %uint 3\n"
        "%base = OpConstant %uint 1065353216\n"
        "%mask = OpConstantComposite %v3uint %base %base %base\n"
        "%input = OpTypePointer Input %v3uint",
    )
    .replace(
        "%read = OpLoad %v3float %distance",
        "%point = OpLoad %v3uint %distance\n"
        "%bits = OpBitwiseOr %v3uint %point %mask\n"
        "%read = OpBitcast %v3float %bits",
    )
)


@pytest.mark.parametrize(
    "stage,builtin,other",
    [
        ("launch-index", "LaunchIdKHR", "LaunchSizeKHR"),
        ("launch-size", "LaunchSizeKHR", "LaunchIdKHR"),
    ],
)
def test_only_a_packed_unsigned_grid_triplet_can_reach_the_color(stage, builtin, other):
    shader = _GRID.replace("LaunchIdKHR", builtin)
    assert vulkan_hits.entry(shader, stage) == "main"
    for old, new in (
        (builtin, other),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        ("OpTypeVector %uint 3", "OpTypeVector %uint 2"),
        ("%base %base %base", "%base %base %int_0"),
        ("OpConstant %uint 1065353216", "OpConstant %uint 1065353217"),
        ("%v3uint %point %mask", "%v3uint %mask %mask"),
        ("OpBitcast %v3float %bits", "OpBitcast %v3float %point"),
        ("OpBitcast %v3float", "OpBitcast %v4float"),
        ("%read %21", "%19 %21"),
    ):
        assert shader.count(old) == 1
        with pytest.raises(InterfaceChanged):
            vulkan_hits.entry(shader.replace(old, new), stage)


def test_only_an_attribute_copy_may_precede_the_vector_payload_write():
    shader = (
        _VECTOR.replace(
            "%main = OpFunction",
            "%temp = OpTypePointer Function %v3float\n%main = OpFunction",
        )
        .replace("%5 = OpLabel", "%5 = OpLabel\n%local = OpVariable %temp Function")
        .replace(
            "%19 = OpLoad %v3float %18",
            "%a = OpLoad %Attributes %attributes\n"
            "%normal = OpCompositeExtract %v3float %a 0\n"
            "OpStore %local %normal\n%19 = OpLoad %v3float %local",
        )
        .replace(
            "%24 = OpCompositeConstruct %v4float %read %21",
            "%x = OpCompositeExtract %float %read 0\n"
            "%y = OpCompositeExtract %float %read 1\n"
            "%z = OpCompositeExtract %float %read 2\n"
            "%24 = OpCompositeConstruct %v4float %x %y %z %21",
        )
    )
    assert vulkan_hits.entry(shader, "origin") == "main"
    for old, new in (
        ("OpStore %local %normal", "OpStore %18 %normal"),
        ("OpStore %local %normal", "OpStore %local %read"),
        ("OpStore %26 %24", "OpStore %local %24"),
        ("%x %y %z %21", "%x %y %y %21"),
    ):
        assert shader.count(old) == 1
        with pytest.raises(InterfaceChanged):
            vulkan_hits.entry(shader.replace(old, new), "origin")


def test_grid_dimensions_and_indices_are_independent_of_the_hit_normal():
    scenes = [
        (0x41140000, (2, 5, 1), (7, 9, 11)),
        (0xC0A00000, (6, 3, 4), (12, 10, 8)),
    ]
    assert len({n for _, point, size in scenes for n in point + size}) == 12
    for seed, point, size in scenes:
        assert all(0 < p < s for p, s in zip(point, size))
        expected = list(vulkan_hits.expected("attributes", seed))
        expected[3] = seed
        expected[12 + 2 : 12 + 8] = point + size
        expected[12 + 26 : 12 + 29] = size
        for stage, values in (("launch-index", point), ("launch-size", size)):
            expected[:3] = [0x3F800000 | value for value in values]
            assert list(vulkan_hits.expected(stage, seed)) == expected


def test_world_vectors_have_distinct_lanes_and_hit_inside_the_fixture():
    values = set()
    for seed in (0x41140000, 0xC0A00000):
        origin, direction = (
            vulkan_hits.expected(stage, seed) for stage in ("origin", "direction")
        )
        for reply in (origin, direction):
            assert reply[:3] == reply[23:26] and reply[3] == seed
            values.update(reply[:3])
        ox, oy, oz, dx, dy, dz = struct.unpack(
            "<6f", struct.pack("<6I", *origin[:3], *direction[:3])
        )
        assert abs(ox + dx) < 0.5 and abs(oy + dy) < 0.5
        assert oz < 0.5 < oz + dz < 1.5
        assert dx * dx + dy * dy + dz * dz != 1.0
    assert len(values) == 12 and 0 not in values


@pytest.mark.parametrize(
    "seed,origin,direction",
    [
        (0x41140000, (-0.125, 0.25, 1.9375), (-0.1875, -0.3125, -0.875)),
        (0xC0A00000, (0.3125, -0.375, 2.1875), (-0.25, 0.4375, -1.125)),
    ],
)
def test_object_origins_receive_the_translation_but_directions_do_not(
    seed, origin, direction
):
    for stage, vector in (("object-origin", origin), ("object-direction", direction)):
        reply = vulkan_hits.expected(stage, seed)
        assert reply[:3] == reply[23:26] and reply[3] == seed
        assert struct.unpack("<3f", struct.pack("<3I", *reply[:3])) == vector
    x, y, z = (o + d for o, d in zip(origin, direction))
    assert abs(x) < 0.5 and abs(y) < 0.5 and 0.5 < z < 1.5


@pytest.mark.parametrize(
    "stage",
    (
        "current",
        "minimum",
        "origin",
        "direction",
        "object-origin",
        "object-direction",
        "launch-index",
        "launch-size",
        "any",
        "closest",
        "flags",
    ),
)
def test_both_ray_starts_need_their_own_caller(tmp_path, stage):
    shaders = {}

    def record(source, shader, environment):
        assert environment == "vulkan1.2"
        output = source.with_suffix(".spv")
        assert output not in shaders
        shaders[output] = shader
        if len(shaders) == 4:
            return None, "failed partner"
        return output, ""

    fixed, reason = vulkan_callables._fixtures(tmp_path, stage, record)
    assert fixed is None and reason == "failed partner"
    assert len(shaders) == 4 and len(set(shaders.values())) == 4


@pytest.mark.parametrize(
    "stage",
    (
        "report",
        "attributes",
        "kind",
        "flags",
        "custom-index",
        "instance-index",
        "geometry-index",
        "primitive-index",
        "launch-index",
        "launch-size",
        "any",
        "closest",
        "current",
        "minimum",
        "origin",
        "direction",
        "object-origin",
        "object-direction",
    ),
)
def test_every_hit_and_miss_word_matters_on_both_launches(tmp_path, stage):
    trace = stage if stage in ("report", "any", "closest") else "attributes"
    launches, records = [], {}
    for seed in (0x41140000, 0xC0A00000):
        directory = tmp_path / str(seed)
        directory.mkdir()
        job = directory / "execute.json"
        launches.append((seed, job))
        records[job] = dict(
            status="executed", runtime=RUNTIME.id, device="llvmpipe", api="vulkan"
        )
        words = vulkan_hits.expected(stage, seed)
        (directory / "caller.bin").write_bytes(struct.pack("<12I", *words[:12]))
        (directory / f"{trace}.bin").write_bytes(struct.pack("<34I", *words[12:]))

    def read():
        return vulkan_callables._readback(RUNTIME, launches, records, stage=stage)

    assert read()[1]["outcome"] == "preserved"
    for _, job in launches:
        for filename in ("caller.bin", f"{trace}.bin"):
            path = job.parent / filename
            good = path.read_bytes()
            for byte in range(3, len(good), 4):
                changed = bytearray(good)
                changed[byte] ^= 0x80
                path.write_bytes(changed)
                data, verdict = read()
                assert data is None and verdict["outcome"] == "diverged"
            path.write_bytes(good[:-4])
            assert read()[1]["outcome"] == "unavailable"
            path.write_bytes(good)
    records[job]["device"] = "other llvmpipe"
    assert read()[1]["outcome"] == "unavailable"
    records[job] = dict(status="unavailable", reason="no procedural support")
    assert read()[1]["outcome"] == "unavailable"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Vulkan hit groups",
)
@pytest.mark.parametrize("name", NAMES)
def test_original_and_translated_hit_stages_are_checked_independently(name):
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the GLSL compiler and SPIR-V tools")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    if name == vulkan_hits.REPORT:
        # Both changes leave every caller word intact.
        old = "reportIntersectionEXT(1.0, 0u)"
        first = "reportIntersectionEXT(1.25, 0u)"
        second = "reportIntersectionEXT(1.0, 71u)"
        reasons = ("report trace word 14", "report trace word 15")
    else:
        old = "vec4(attributes.normal, 1.0)"
        first = "vec4(attributes.normal.zyx, 1.0)"
        second = "vec4(9.25, -12.5, 6.75, 1.0)"
        reasons = ("Reply 9.25, caller word 0", "Reply -5.0, caller word 0")
    assert all(old in s for s in row.sources)
    damage = translated.replace(old, first)
    jobs = [
        row,
        replace(row, sources=(native, damage)),
        replace(row, sources=(native, translated.replace(old, second))),
        replace(row, sources=(native.replace(old, first), damage)),
    ]
    (good, bad, other, reference), used = execution.run(jobs, runtime.id, workers=1)
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for result, reason in zip((bad, other), reasons):
        assert result.runtime == runtime.id and result.outcome == "wrong"
        assert execution.failure(result.detail) == execution.DIVERGED
        assert reason in result.detail
    assert not reference.runtime and "native probe diverged" in reference.unrun


@pytest.mark.parametrize(
    "stage,fixture", [("report", _REPORT), ("attributes", _ATTRIBUTES)]
)
def test_rust_hit_interfaces_require_both_memory_model_declarations(stage, fixture):
    text = fixture.replace(
        "OpCapability RayTracingKHR",
        "OpCapability RayTracingKHR\nOpCapability VulkanMemoryModel",
    )
    both = text.replace("Logical GLSL450", "Logical Vulkan")
    assert vulkan_hits.entry(both, stage, rust=True) == "main"
    for incomplete in (
        text,
        fixture,
        fixture.replace("Logical GLSL450", "Logical Vulkan"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_hits.entry(incomplete, stage, rust=True)
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(both, stage)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Rust hit groups",
)
@pytest.mark.parametrize("name", NAMES)
def test_checked_rust_hit_binaries_observe_the_selected_stage(name):
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    row = runner.run_output(construct_feature("rust", name), "rust")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    if name == vulkan_hits.REPORT:
        # The normal stays correct. Only the independent observer sees the kind.
        old, new = "report_intersection(1.0, 0)", "report_intersection(1.0, 71)"
        reason = "report trace word 15"
    else:
        # Native writes normal.extend(1.0), translated writes four components.
        old, new = "1.0);", "0.0);"
        reason = "caller word 3"
    assert all(source.count(old) == 1 for source in row.sources)
    damaged = translated.replace(old, new)
    jobs = [
        row,
        replace(row, sources=(native, damaged)),
        replace(row, sources=(native.replace(old, new), damaged)),
    ]
    (good, wrong, reference), used = execution.run(jobs, runtime.id, workers=1)
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert wrong.runtime == runtime.id and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert reason in wrong.detail
    assert not reference.runtime and "native probe diverged" in reference.unrun
