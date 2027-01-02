"""Use the loaded reference and require the untouched words after a scalar comparison."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes, vulkan_resources
from tests.conformance.interface import InterfaceChanged
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_sample_interface as interface
from tools.coverage import vulkan_sampling as sampling
from tools.coverage.model import Feature, Param, Signature, Type

_METHOD = "sample_depth_reference"


def _feature(biased):
    scalar = Type("float")
    inputs = (
        Param(Type.other("Image!(2D, type=f32, sampled, depth)")),
        Param(Type.other("Sampler")),
        Param(Type("float", (2,))),
        Param(scalar),
    )
    counterpart = (Param(Type.other("sampler2DShadow")), Param(Type("float", (3,))))
    if biased:
        inputs += (Param(Type.other("SampleParams(bias)")),)
        counterpart += (Param(scalar),)
    return Feature(
        "rust",
        "function",
        "Image::" + _METHOD + ("_with(bias)" if biased else ""),
        Signature(scalar, inputs),
        group="image",
        stage="fragment",
        crossgl="texture",
        spelling="." + _METHOD + ("_with" if biased else ""),
        counterpart=Signature(scalar, counterpart),
    )


@pytest.mark.parametrize("biased", [False, True])
def test_companion_keeps_the_reference_separate_from_the_varying(biased):
    feature = _feature(biased)
    assert sampling.supports(feature)
    assert not sampling.supports(replace(feature, crossgl="textureProj"))
    assert not sampling.supports(replace(feature, spelling=".sample"))
    assert not sampling.supports(
        replace(feature, counterpart=_feature(not biased).counterpart)
    )
    native = sampling.gradient(probes.DIALECTS, feature)
    crossgl = sampling.gradient(probes.DIALECTS, feature, crossgl=True)
    assert "Vec2::new(fin[i] + uv.x, fin[i + 1] + uv.y)" in native
    assert "vec3(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y, fin[i + 2u])" in crossgl
    assert "Image!(2D, type=f32, sampled, depth)" in native
    assert "sampler2DShadow" in crossgl
    if biased:
        assert (
            "u0.sample_depth_reference_with(*u1, coord, fin[i + 2], spirv_std::image::sample_with::bias(fin[i + 3]))"
            in native
        )
        assert "texture(u0, coord, fin[i + 3u])" in crossgl
    else:
        assert "u0.sample_depth_reference(*u1, coord, fin[i + 2])" in native
        assert "texture(u0, coord)" in crossgl


# Both bindings use the same storage type. One layout annotation must prove both.
def _module(biased, *, projected=False):
    vector = "%v3 = OpTypeVector %f 3\n" if projected else ""
    fourth = "%four = OpConstant %u 4\n" if projected else ""
    divisor = (
        "%kq = OpInBoundsAccessChain %pf %a %three\n%q = OpLoad %f %kq\n"
        if projected
        else ""
    )
    coords = "%v3 %x %y %q" if projected else "%v2 %x %y"
    operation = (
        "OpImageSampleProjDrefImplicitLod"
        if projected
        else "OpImageSampleDrefImplicitLod"
    )
    index = "%four" if projected else "%three"
    bias = (
        f"%kb = OpInBoundsAccessChain %pf %a {index}\n%bias = OpLoad %f %kb\n"
        if biased
        else ""
    )
    operand = " Bias %bias" if biased else ""
    return f"""OpCapability Shader
OpCapability VulkanMemoryModel
OpExtension "SPV_KHR_vulkan_memory_model"
OpMemoryModel Logical Vulkan
OpEntryPoint Fragment %main "probe" %color
OpExecutionMode %main OriginUpperLeft
OpDecorate %color Location 0
OpDecorate %fin DescriptorSet 0
OpDecorate %fin Binding 0
OpDecorate %fin NonWritable
OpDecorate %outp DescriptorSet 0
OpDecorate %outp Binding 1
OpDecorate %block Block
OpDecorate %array ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 8
OpDecorate %sampler DescriptorSet 0
OpDecorate %sampler Binding 9
%f = OpTypeFloat 32
%v = OpTypeVector %f 4
%v2 = OpTypeVector %f 2
{vector}%u = OpTypeInt 32 0
%zero = OpConstant %u 0
%one = OpConstant %u 1
%two = OpConstant %u 2
%three = OpConstant %u 3
{fourth}%z = OpConstant %f 0
%clear = OpConstantComposite %v %z %z %z %z
%color_type = OpTypePointer Output %v
%color = OpVariable %color_type Output
%array = OpTypeRuntimeArray %f
%block = OpTypeStruct %array
%pb = OpTypePointer StorageBuffer %block
%pa = OpTypePointer StorageBuffer %array
%pf = OpTypePointer StorageBuffer %f
%fin = OpVariable %pb StorageBuffer
%outp = OpVariable %pb StorageBuffer
%depth = OpTypeImage %f 2D 1 0 0 1 Unknown
%combined = OpTypeSampledImage %depth
%pi = OpTypePointer UniformConstant %depth
%image = OpVariable %pi UniformConstant
%st = OpTypeSampler
%ps = OpTypePointer UniformConstant %st
%sampler = OpVariable %ps UniformConstant
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%start = OpLabel
%a = OpInBoundsAccessChain %pa %fin %zero
%b = OpInBoundsAccessChain %pa %outp %zero
%k0 = OpInBoundsAccessChain %pf %a %zero
%k1 = OpInBoundsAccessChain %pf %a %one
%k2 = OpInBoundsAccessChain %pf %a %two
%o = OpInBoundsAccessChain %pf %b %zero
%x = OpLoad %f %k0
%y = OpLoad %f %k1
%ref = OpLoad %f %k2
{divisor}{bias}%coord = OpCompositeConstruct {coords}
%tex = OpLoad %depth %image
%sm = OpLoad %st %sampler
%pair = OpSampledImage %combined %tex %sm
%r = {operation} %f %pair %coord %ref{operand}
OpStore %o %r
OpStore %color %clear
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize("biased", [False, True])
def test_depth_sample_requires_the_exact_scalar_slots_and_comparison(biased):
    source = _module(biased)

    def validate(module):
        return interface.entry(
            module, "probe", 8, 9, varying=False, biased=biased, shadow=True
        )

    image, sampler = validate(source)
    assert image["format"] == "depth32f" and image["type"] == vulkan_resources.SAMPLED
    assert sampler["type"] == vulkan_resources.SAMPLER
    assert image["compares"] and sampler["compares"]
    with pytest.raises(InterfaceChanged):
        interface.entry(source, "probe", 8, 9, varying=False, biased=biased)
    changes = [
        ("2D 1 0 0", "2D 2 0 0"),
        ("ArrayStride 4", "ArrayStride 16"),
        ("Binding 9", "Binding 2"),
        ("DrefImplicitLod", "ImplicitLod"),
        ("%coord %ref", "%coord %x"),
        ("%coord %ref", "%coord %z"),
        ("%v2 %x %y", "%v2 %x %ref"),
        ("%v2 %x %y", "%v2 %x %x"),
        ("%b %zero", "%b %one"),
        ("OpStore %o %r", "OpStore %o %ref"),
    ]
    if biased:
        changes += [("%coord %ref", "%coord %bias"), (" Bias %bias", " Bias %ref")]
    for old, new in changes:
        assert source.count(old) == 1
        with pytest.raises(InterfaceChanged):
            validate(source.replace(old, new))


@pytest.mark.parametrize("biased", [False, True])
def test_depth_references_span_the_two_adjacent_binary32_values(biased):
    method = sampling._METHODS[_feature(biased).name]
    schedule = sampling._schedule(method)
    passed = (1, 1, 0, 0, 1)
    alternative = (0, 0, 0, 1, 0)
    expected = (
        [
            (0, 1, passed),
            (1, 0, alternative),
            (1, 1, passed),
            (2, 0, passed),
            (2, -1, alternative),
        ]
        if biased
        else [(0, None, passed), (2, None, passed)]
    )
    assert len(schedule) == len(expected)
    for draw, (slope, amount, values) in zip(schedule, expected):
        assert (draw.texels_per_pixel, draw.bias) == (slope, amount)
        center = 0x3ED00000 if slope else 0x3EF00000
        assert len(draw.frames) == 5
        for i, (frame, bit) in enumerate(zip(draw.frames, values)):
            ref = center + (-1, 0, 1, 0, 0)[i]
            if slope and i >= 3:
                ref = 0x3E800000
            x, y = (0.375, 0.875) if i < 3 else (-0.625, 1.625)
            bias = amount if biased else 13
            words = struct.pack("<ffIf", x, y, ref, bias)
            assert sampling._coordinates(frame, draw) == words + sampling._GUARD
            assert sampling._value(frame, draw) == struct.pack("<f", bit) + b"\xa5" * 12


def test_transposing_both_varying_axes_changes_the_unbiased_comparison():
    original, gradient = sampling._schedule(sampling._METHODS[_feature(False).name])
    assert original.level == 0 and gradient.level == 1
    # On the wrapped frame the varying moves the point into mip texel (1, 0).
    # Swapping the full coordinate selects (0, 1), whose depth is 19/64.
    frame = gradient.frames[-2]
    assert sampling._texel(frame, gradient) == (1, 0)
    assert 12 / 64 < frame[3] < 19 / 64
    assert sampling._value(frame, gradient)[:4] == bytes(4)


def test_depth_upload_and_scalar_output_guard(tmp_path):
    records = interface.entry(_module(False), "probe", 8, 9, varying=False, shadow=True)
    draw = sampling._schedule(sampling._METHODS[_feature(False).name])[0]
    frame = draw.frames[-1]
    sampling._prepare(tmp_path, records, frame, draw)
    assert (tmp_path / "resources.txt").read_text().splitlines() == [
        "0 8 2 1 126 1 1 4 4 1 1 2 1 1 resource0.bin",
        "0 9 0 1 0 0 0 1 1 1 1 1 1 1 -",
    ]
    texels = [
        ((7 * index + 29 + 5 * level) % 61) / 64
        for level, size in [(0, 16), (1, 4)]
        for index in range(size)
    ]
    assert (tmp_path / "resource0.bin").read_bytes() == struct.pack("<20f", *texels)
    initial = (tmp_path / "output.bin").read_bytes()
    expected = struct.pack("<f", 1.0) + initial[4:]
    for i in (4, 12, 16, len(initial) - 4):
        damaged = bytearray(initial)
        damaged[i] ^= 1
        result = sampling._difference(draw, frame, "output.bin", expected, damaged)
        assert result["outcome"] == "memory-corruption"
        assert not result["outputGuardIntact"]
        assert f"word {i//4} " in result["message"]


def _projected_feature(biased):
    base = _feature(biased)
    scalar = Type("float")
    inputs = (
        Param(Type.other("Image!(2D, type=f32, sampled, depth)")),
        Param(Type.other("Sampler")),
        Param(Type.other("ProjectiveDepth")),
    )
    counterpart = (Param(Type.other("sampler2DShadow")), Param(Type("float", (4,))))
    if biased:
        inputs += (Param(Type.other("SampleParams(bias)")),)
        counterpart += (Param(scalar),)
    name = _METHOD + "_with_project_coordinate"
    return replace(
        base,
        name="Image::" + name + ("_with(bias)" if biased else ""),
        signature=Signature(scalar, inputs),
        spelling="." + name + ("_with" if biased else ""),
        crossgl="textureProj",
        counterpart=Signature(scalar, counterpart),
    )


@pytest.mark.parametrize("biased", [False, True])
def test_projected_shadow_pairs_the_divisor_with_xy(biased):
    feature = _projected_feature(biased)
    assert sampling.supports(feature)
    assert not sampling.supports(replace(feature, crossgl="texture"))
    assert not sampling.supports(replace(feature, signature=_feature(biased).signature))
    assert not sampling.supports(
        replace(feature, counterpart=_feature(biased).counterpart)
    )
    native = sampling.gradient(probes.DIALECTS, feature)
    crossgl = sampling.gradient(probes.DIALECTS, feature, crossgl=True)
    assert "Vec3::new(fin[i] + uv.x, fin[i + 1] + uv.y, fin[i + 3])" in native
    assert f"u0{feature.spelling}(*u1, coord, fin[i + 2]" in native
    assert (
        "vec4(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y, fin[i + 2u], fin[i + 3u])"
        in crossgl
    )
    if biased:
        assert "spirv_std::image::sample_with::bias(fin[i + 4])" in native
        assert "textureProj(u0, coord, fin[i + 4u])" in crossgl
    else:
        assert "textureProj(u0, coord)" in crossgl


@pytest.mark.parametrize("biased", [False, True])
def test_projected_shadow_reads_all_operands_in_order(biased):
    source = _module(biased, projected=True)

    def validate(text):
        return interface.entry(
            text,
            "probe",
            8,
            9,
            varying=False,
            biased=biased,
            shadow=True,
            projected=True,
        )

    image, sampler = validate(source)
    assert image["format"] == "depth32f" and image["compares"] and sampler["compares"]
    with pytest.raises(InterfaceChanged):
        interface.entry(
            source, "probe", 8, 9, varying=False, biased=biased, shadow=True
        )
    changes = [
        ("ProjDrefImplicitLod", "DrefImplicitLod"),
        ("%v3 %x %y %q", "%v3 %x %y %ref"),
        ("%coord %ref", "%coord %q"),
        ("%a %three", "%a %two"),
        ("%v3 %x %y %q", "%v3 %q %y %x"),
    ]
    if biased:
        changes += [
            ("%coord %ref", "%coord %bias"),
            (" Bias %bias", " Bias %q"),
            ("%v3 %x %y %q", "%v3 %x %bias %q"),
        ]
    for old, new in changes:
        assert source.count(old) == 1
        with pytest.raises(InterfaceChanged):
            validate(source.replace(old, new))


@pytest.mark.parametrize("biased", [False, True])
def test_projected_depth_divides_the_reference_as_well_as_the_coordinates(biased):
    method = sampling._METHODS[_projected_feature(biased).name]
    schedule = sampling._schedule(method)
    assert method.route == "projected-shadow"
    # Texels per pixel before projection, divisor, bias, selected level, comparison bits.
    expected = [
        (0, 1, 1, 0, "11001"),
        (0, 2, 1, 0, "11010"),
        (2, 1, 0, 1, "00001"),
        (2, 2, 0, 0, "11110"),
        (2, 1, -1, 0, "11101"),
        (2, 2, 1, 1, "11001"),
    ]
    if not biased:
        expected = [(s, q, None, level, bits) for s, q, _, level, bits in expected[:4]]
    assert len(schedule) == len(expected)
    for draw, (slope, divisor, amount, level, bits) in zip(schedule, expected):
        assert (draw.texels_per_pixel, draw.divisor, draw.bias, draw.level) == (
            slope,
            divisor,
            amount,
            level,
        )
        assert len(draw.frames) == 5
        for i, (frame, bit) in enumerate(zip(draw.frames, bits)):
            x, y = (0.625, 0.125) if i < 3 else (-0.625, 2.875)
            ref = 0x3F180000 if slope or i >= 3 else 0x3E600000
            ref += (-1, 0, 1, 0, 0)[i]
            bias = amount if biased else 13
            words = struct.pack("<ffIff", x, y, ref, divisor, bias)
            assert sampling._coordinates(frame, draw) == words + sampling._GUARD
            assert (
                sampling._value(frame, draw)
                == struct.pack("<f", int(bit)) + b"\xa5" * 12
            )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("projected", [False, True])
def test_shadow_fragments_on_lavapipe(projected):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    if not runtimes.provision(runtime).available:
        pytest.skip("requires lavapipe")
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    make_feature = _projected_feature if projected else _feature
    jobs = [
        (make_feature(biased), direction, "rust")
        for biased in (False, True)
        for direction in ("input", "output")
    ]
    rows = runner.run(jobs, workers=1)
    assert len(rows) == len(jobs)
    for row, (feature, direction, _) in zip(rows, jobs):
        assert execution.executable(row) and row.direction == direction
        assert row.sources[0] == probes.build(feature, "rust").source
        assert row.companion_sources[0] == sampling.gradient(probes.DIALECTS, feature)
        for source in (row.sources[0], row.companion_sources[0]):
            assert f"u0{feature.spelling}(" in source
    checked, used = execution.run(rows, runtime.id, workers=1)
    assert len(checked) == len(rows) and used == [runtime.id]
    assert all(
        row.outcome == "supported" and row.runtime == runtime.id for row in checked
    )
    cleared, used = execution.run(checked, "none")
    assert not used and all(not row.runtime and row.unrun for row in cleared)
