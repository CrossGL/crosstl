"""A valid sample operation does not prove the rest of the fragment is safe to run."""

import pytest

from tests.conformance import vulkan_resources
from tests.conformance.interface import InterfaceChanged
from tools.coverage import vulkan_sample_interface as sampling

_MODULE = """OpCapability Shader
OpCapability VulkanMemoryModel
OpExtension "SPV_KHR_vulkan_memory_model"
OpMemoryModel Logical Vulkan
OpEntryPoint Fragment %main "probe" %color
OpExecutionMode %main OriginUpperLeft
OpDecorate %color Location 0
OpDecorate %fin DescriptorSet 0
OpDecorate %fin Binding 0
OpDecorate %in Block
OpDecorate %x ArrayStride 4
OpMemberDecorate %in 0 Offset 0
OpDecorate %outp DescriptorSet 0
OpDecorate %outp Binding 1
OpDecorate %out Block
OpDecorate %y ArrayStride 16
OpMemberDecorate %out 0 Offset 0
OpDecorate %tex DescriptorSet 0
OpDecorate %tex Binding 8
%float = OpTypeFloat 32
%v = OpTypeVector %float 4
%v2 = OpTypeVector %float 2
%u = OpTypeInt 32 0
%zero = OpConstant %u 0
%one = OpConstant %u 1
%z = OpConstant %float 0
%clear = OpConstantComposite %v %z %z %z %z
%p = OpTypePointer Output %v
%color = OpVariable %p Output
%x = OpTypeRuntimeArray %float
%y = OpTypeRuntimeArray %v
%in = OpTypeStruct %x
%out = OpTypeStruct %y
%pi = OpTypePointer StorageBuffer %in
%po = OpTypePointer StorageBuffer %out
%px = OpTypePointer StorageBuffer %x
%py = OpTypePointer StorageBuffer %y
%pf = OpTypePointer StorageBuffer %float
%pv = OpTypePointer StorageBuffer %v
%fin = OpVariable %pi StorageBuffer
%outp = OpVariable %po StorageBuffer
%image = OpTypeImage %float 2D 2 0 0 1 Unknown
%combined = OpTypeSampledImage %image
%ptr = OpTypePointer UniformConstant %combined
%tex = OpVariable %ptr UniformConstant
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%start = OpLabel
%a = OpInBoundsAccessChain %px %fin %zero
%b = OpInBoundsAccessChain %py %outp %zero
%i = OpInBoundsAccessChain %pf %a %zero
%j = OpInBoundsAccessChain %pf %a %one
%o = OpInBoundsAccessChain %pv %b %zero
%s = OpLoad %float %i
%t = OpLoad %float %j
%coord = OpCompositeConstruct %v2 %s %t
%sampler = OpLoad %combined %tex
%r = OpImageSampleImplicitLod %v %sampler %coord
OpStore %o %r
OpStore %color %clear
OpReturn
OpFunctionEnd
"""


def test_bias_must_reach_the_sample_from_the_exact_input_slot():
    biased = (
        _MODULE.replace(
            "%one = OpConstant %u 1", "%one = OpConstant %u 1\n%two = OpConstant %u 2"
        )
        .replace(
            "%coord = OpCompositeConstruct",
            "%k = OpInBoundsAccessChain %pf %a %two\n%bias = OpLoad %float %k\n%coord = OpCompositeConstruct",
        )
        .replace("%sampler %coord", "%sampler %coord Bias %bias")
    )
    assert sampling.entry(biased, "probe", 8, None, varying=False, biased=True)
    with pytest.raises(InterfaceChanged):
        sampling.entry(biased, "probe", 8, None, varying=False)
    for module in (
        _MODULE,
        biased.replace("%a %two", "%a %one"),
        biased.replace("Bias %bias", "Bias %s"),
        biased.replace("%v2 %s %t", "%v2 %bias %t"),
        biased.replace("Bias %bias", "Bias %z"),
        biased.replace("Bias %bias", "Lod %bias"),
        biased.replace("Bias %bias", "Bias|Offset %bias %coord"),
    ):
        with pytest.raises(InterfaceChanged):
            sampling.entry(module, "probe", 8, None, varying=False, biased=True)


def _projected_module(biased):
    module = (
        _MODULE.replace("%v2 = OpTypeVector %float 2", "%v3 = OpTypeVector %float 3")
        .replace(
            "%one = OpConstant %u 1", "%one = OpConstant %u 1\n%two = OpConstant %u 2"
        )
        .replace(
            "%coord = OpCompositeConstruct %v2 %s %t",
            "%k = OpInBoundsAccessChain %pf %a %two\n%q = OpLoad %float %k\n"
            "%coord = OpCompositeConstruct %v3 %s %t %q",
        )
        .replace("OpImageSampleImplicitLod", "OpImageSampleProjImplicitLod")
    )
    if biased:
        module = (
            module.replace(
                "%two = OpConstant %u 2",
                "%two = OpConstant %u 2\n%three = OpConstant %u 3",
            )
            .replace(
                "%coord = OpCompositeConstruct",
                "%l = OpInBoundsAccessChain %pf %a %three\n%bias = OpLoad %float %l\n%coord = OpCompositeConstruct",
            )
            .replace("%sampler %coord", "%sampler %coord Bias %bias")
        )
    return module


@pytest.mark.parametrize("biased", [False, True])
def test_projection_and_bias_expect_distinct_input_slots(biased):
    source = _projected_module(biased)

    def validate(text, projected=True):
        return sampling.entry(
            text, "probe", 8, None, varying=False, biased=biased, projected=projected
        )

    assert validate(source)
    with pytest.raises(InterfaceChanged):
        validate(source, projected=False)
    changes = [
        ("ProjImplicitLod", "ImplicitLod"),
        ("%v3 %s %t %q", "%v3 %s %t %s"),
        ("%v3 %s %t %q", "%v3 %s %q %t"),
        ("%v3 %s %t %q", "%v3 %q %t %q"),
        (
            "%r = OpImageSample",
            "%extra = OpImageSampleImplicitLod %v %sampler %coord\n%r = OpImageSample",
        ),
    ]
    if biased:
        changes += [("Bias %bias", "Bias %q"), ("%v3 %s %t %q", "%v3 %s %t %bias")]
    for original, changed in changes:
        assert source.count(original) == 1
        with pytest.raises(InterfaceChanged):
            validate(source.replace(original, changed))


def test_requires_the_original_descriptor_layout_and_requested_fragment_inputs():
    [texture] = sampling.entry(_MODULE, "probe", 8, None, varying=False)
    assert texture["type"] == vulkan_resources.COMBINED and texture["dimension"] == "2D"
    for args in (
        ("probe", 8, 2, False),
        ("main", 8, None, False),
        ("probe", 8, None, True),
    ):
        with pytest.raises(InterfaceChanged):
            sampling.entry(_MODULE, *args[:3], varying=args[3])


def _separate(image, sampler):
    return (
        _MODULE.replace(
            "%tex Binding 8",
            f"%tex Binding {image}\nOpDecorate %sample DescriptorSet 0\nOpDecorate %sample Binding {sampler}",
        )
        .replace(
            "%ptr = OpTypePointer UniformConstant %combined",
            "%sampler_type = OpTypeSampler\n%sp = OpTypePointer UniformConstant %sampler_type\n"
            "%sample = OpVariable %sp UniformConstant\n%ptr = OpTypePointer UniformConstant %image",
        )
        .replace(
            "%sampler = OpLoad %combined %tex",
            "%src = OpLoad %image %tex\n%sm = OpLoad %sampler_type %sample\n"
            "%sampler = OpSampledImage %combined %src %sm",
        )
    )


@pytest.mark.parametrize("image,sampler", [(8, 9), (8, 2), (2, 3)])
def test_accept_only_the_separate_descriptors_for_this_role(image, sampler):
    split = _separate(image, sampler)
    records = sampling.entry(split, "probe", image, sampler, varying=False)
    assert {r["type"]: r["binding"] for r in records} == {
        vulkan_resources.SAMPLED: image,
        vulkan_resources.SAMPLER: sampler,
    }
    with pytest.raises(InterfaceChanged):
        sampling.entry(split, "probe", sampler, image, varying=False)
    with pytest.raises(InterfaceChanged):
        sampling.entry(
            split.replace("%src %sm", "%sm %src"),
            "probe",
            image,
            sampler,
            varying=False,
        )


def _query_module(varying):
    source = (
        _separate(8, 9)
        .replace("OpCapability Shader", "OpCapability Shader\nOpCapability ImageQuery")
        .replace("%y ArrayStride 16", "%y ArrayStride 8")
        .replace("%y = OpTypeRuntimeArray %v", "%y = OpTypeRuntimeArray %v2")
        .replace(
            "%o = OpInBoundsAccessChain %pv %b %zero",
            "%ox = OpInBoundsAccessChain %pf %b %zero %zero\n"
            "%oy = OpInBoundsAccessChain %pf %b %zero %one",
        )
        .replace("OpImageSampleImplicitLod %v", "OpImageQueryLod %v2")
        .replace(
            "OpStore %o %r",
            "%xval = OpCompositeExtract %float %r 0\n"
            "%yval = OpCompositeExtract %float %r 1\n"
            "OpStore %ox %xval\nOpStore %oy %yval",
        )
    )
    if not varying:
        return source
    return (
        source.replace('"probe" %color', '"probe" %color %uv')
        .replace("%color Location 0", "%color Location 0\nOpDecorate %uv Location 0")
        .replace(
            "%color = OpVariable",
            "%pu = OpTypePointer Input %v2\n%pc = OpTypePointer Input %float\n"
            "%uv = OpVariable %pu Input\n%color = OpVariable",
        )
        .replace(
            "%coord = OpCompositeConstruct %v2 %s %t",
            "%cx = OpInBoundsAccessChain %pc %uv %zero\n"
            "%cy = OpInBoundsAccessChain %pc %uv %one\n"
            "%ux = OpLoad %float %cx\n%uy = OpLoad %float %cy\n"
            "%sx = OpFAdd %float %s %ux\n%ty = OpFAdd %float %t %uy\n"
            "%coord = OpCompositeConstruct %v2 %sx %ty",
        )
    )


@pytest.mark.parametrize("varying", [False, True])
def test_query_preserves_coordinate_axes_and_both_result_components(varying):
    source = _query_module(varying)

    def validate(text, **options):
        return sampling.entry(
            text, "probe", 8, 9, varying=varying, query=True, **options
        )

    assert validate(source)
    for option in ("biased", "projected", "shadow"):
        with pytest.raises(InterfaceChanged):
            validate(source, **{option: True})
    with pytest.raises(InterfaceChanged):
        sampling.entry(source, "probe", 8, 9, varying=varying)

    changes = [
        ("OpCapability ImageQuery", ""),
        ("OriginUpperLeft", "EarlyFragmentTests"),
        ("%y ArrayStride 8", "%y ArrayStride 16"),
        ("%float 2D 2 0 0", "%float 2D 1 0 0"),
        ("%pf %b %zero %one", "%pf %b %one %zero"),
        ("OpCompositeExtract %float %r 1", "OpCompositeExtract %float %r 0"),
        ("OpStore %ox %xval", "OpStore %ox %yval"),
        ("OpStore %oy %yval", "OpStore %oy %s"),
        ("OpStore %oy %yval", "OpStore %oy %yval\nOpStore %i %s"),
        (
            "%r = OpImageQueryLod",
            "%other = OpImageQueryLod %v2 %sampler %coord\n%r = OpImageQueryLod",
        ),
        (
            "%r = OpImageQueryLod",
            "%other = OpImageSampleImplicitLod %v %sampler %coord\n%r = OpImageQueryLod",
        ),
    ]
    if varying:
        assert validate(source.replace("%s %ux", "%ux %s"))
        changes += [("%sx %ty", "%ty %sx"), ("%s %ux", "%s %uy"), ("%s %ux", "%t %ux")]
    else:
        changes.append(("%v2 %s %t", "%v2 %t %s"))
    for original, changed in changes:
        assert source.count(original) == 1
        with pytest.raises(InterfaceChanged):
            validate(source.replace(original, changed))


@pytest.mark.parametrize(
    "before,after",
    [
        ("OpCapability Shader", "OpCapability Shader\nOpCapability Geometry"),
        ("OriginUpperLeft", "EarlyFragmentTests"),
        ("Logical Vulkan", "Logical GLSL450"),
        ("%fin Binding 0", "%fin Binding 3"),
        ("%fin Binding 0", "%fin Binding 0\nOpDecorate %fin Binding 0"),
        ("OpVariable %p Output", "OpVariable %p Output %clear"),
        ("%outp DescriptorSet 0", "%outp DescriptorSet 1"),
        ("%x ArrayStride 4", "%x ArrayStride 16"),
        ("%out 0 Offset 0", "%out 0 Offset 16"),
        ("%color Location 0", "%color Location 1"),
        ("%tex Binding 8", "%tex Binding 9"),
        ("%float 2D 2 0 0", "%float 2D 2 1 0"),
        ("%pf %a %one", "%pf %a %zero"),
        ("%pv %b %zero", "%pv %b %one"),
        ("%pv %b %zero", "%pv %b %t"),
        ("OpLoad %float %i", "OpLoad %float %i Aligned 8"),
        ("OpStore %o %r", "OpStore %o %r\nOpStore %i %t"),
        ("OpStore %o %r", "OpStore %o %clear"),
        ("OpStore %color %clear", ""),
        ("%sampler %coord", "%sampler %coord Bias %z"),
        ("%sampler %coord", "%tex %coord"),
        ("OpImageSampleImplicitLod", "OpImageSampleExplicitLod"),
        ("OpStore %o %r", "OpKill"),
    ],
)
def test_reject_changed_layout_unsafe_storage_or_an_unobserved_sample(before, after):
    assert _MODULE.count(before) == 1
    with pytest.raises(InterfaceChanged):
        sampling.entry(_MODULE.replace(before, after), "probe", 8, None, varying=False)
