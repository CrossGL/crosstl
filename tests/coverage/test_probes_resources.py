"""Probes for features that take textures, samplers, images, objects or constant arguments."""

import pytest

from tests.conformance import interface, vulkan_resources
from tools.coverage import lowering, probes, runner, validators
from tools.coverage.features.common import prototype
from tools.coverage.model import (
    STRING,
    VOID,
    Feature,
    Param,
    Signature,
    Type,
)

from .glsl_features import feature


def method(owner, name, result, *params):
    return Feature(
        "hlsl",
        "method",
        f"{owner}.{name}",
        Signature(result, tuple(Param(p) for p in params)),
        group=owner,
        crossgl=name,
        spelling=name,
    )


def dimensions_query(owner, width):
    return Feature(
        "hlsl",
        "method",
        f"{owner}.GetDimensions",
        Signature(VOID, (Param(Type("uint"), "out"),) * width),
        group=owner,
        crossgl="GetDimensions",
        spelling="GetDimensions",
    )


@pytest.mark.parametrize(
    ("owner", "width"),
    [
        ("Buffer", 1),
        ("StructuredBuffer", 2),
        ("Texture3D", 3),
        ("RWTexture2DMSArray", 4),
    ],
)
@pytest.mark.parametrize(
    ("language", "vector"), [("hlsl", "uint"), ("crossgl", "uvec")]
)
def test_get_dimensions_stores_every_output_in_declaration_order(
    owner, width, language, vector
):
    query = dimensions_query(owner, width)
    probe = probes.build(query, language)
    values = ", ".join(f"a{i}" for i in range(width))
    call = f"obj.GetDimensions({values});"
    result = values if width == 1 else f"{vector}{width}({values})"
    assert probe.source.count(call) == 1
    assert probe.source.index(call) < probe.source.index(f"outp[i] = {result};")
    assert call not in probes.build(query, language, baseline=True).source


@pytest.mark.skipif(
    not lowering.can_lower("hlsl"), reason="dxc or spirv-dis is not installed"
)
def test_get_dimensions_keeps_the_native_buffer_query_live():
    probe = probes.build(dimensions_query("Buffer", 1), "hlsl")
    assembly, log = lowering.lower("hlsl", probe.source, probe.entry)
    assert assembly, log
    assert "OpImageQuerySize" in assembly


def test_64_bit_integers_are_read_through_32_bit_buffers_in_hlsl():
    exchange = method(
        "RWByteAddressBuffer",
        "InterlockedExchange64",
        Type.other("void"),
        Type("uint"),
        Type("int64"),
    )
    source = probes.build(exchange, "hlsl").source
    assert "int64_t a1 = (int64_t)iin[i + 0u];" in source
    assert "obj.InterlockedExchange64(a0, a1);" in source
    assert (
        "int64_t a1 = int64_t(iin[i + 0u]);" in probes.build(exchange, "crossgl").source
    )


@pytest.mark.parametrize("language", ["hlsl", "crossgl"])
@pytest.mark.parametrize(
    "name,index", [("InterlockedExchange", 2), ("InterlockedCompareExchange", 3)]
)
def test_byte_address_exchange_stores_original_value(language, name, index):
    owner = "RWByteAddressBuffer"
    word = Type("uint")
    exchange = Feature(
        "hlsl",
        "method",
        f"{owner}.{name}",
        Signature(VOID, (Param(word),) * index + (Param(word, "out"),)),
        group=owner,
        crossgl=name,
        spelling=name,
    )
    shader = probes.build(exchange, language).source
    assert shader.count(f"obj.{name}(") == 1
    assert shader.index(f"obj.{name}(") < shader.index(f"outp[i] = a{index};")
    assert name not in probes.build(exchange, language, baseline=True).source


SAMPLE_LEVEL = method(
    "Texture2D",
    "SampleLevel",
    Type("float", (4,)),
    Type.other("sampler"),
    Type("float", (2,)),
    Type("float"),
)


def test_method_probe_declares_its_object_and_sampler():
    source = probes.build(SAMPLE_LEVEL, "hlsl").source
    assert "Texture2D<float4> obj : register(t4);" in source
    assert "SamplerState smp : register(s0);" in source
    assert "float4 r = obj.SampleLevel(smp, a1, a2);" in source
    crossgl = probes.build(SAMPLE_LEVEL, "crossgl").source
    assert "        Texture2D<vec4> obj;" in crossgl
    assert "        SamplerState smp;" in crossgl
    assert "vec4 r = obj.SampleLevel(smp, a1, a2);" in crossgl


VEC4 = Type("float", (4,))
BUFFER_LOAD = method("Buffer", "Load", VEC4, Type("int"))


@pytest.mark.parametrize(
    ("feature", "input_name", "descriptors"),
    [
        (
            SAMPLE_LEVEL,
            "fin",
            {2: vulkan_resources.SAMPLER, 4: vulkan_resources.SAMPLED},
        ),
        (BUFFER_LOAD, "iin", {4: vulkan_resources.UNIFORM_TEXEL}),
    ],
    ids=["sample", "texel-buffer"],
)
def test_method_probes_keep_the_harness_buffer_slots(
    tmp_path, feature, input_name, descriptors
):
    probe = probes.build(feature, "hlsl")
    rust = runner.translate(probe.source, probe.suffix, "rust", "directx")
    assert (
        f"#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] {input_name}:"
        in rust
    )
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp:" in rust
    assert "#[spirv(descriptor_set = 0, binding = 4)] obj: &Image!" in rust
    path = tmp_path / "probe.spvasm"
    path.write_text(runner.translate(probe.source, probe.suffix, "vulkan", "directx"))
    found = interface.interface(path, "spirv", 1)
    assert found["bindings"] == (0, 1)
    assert {r["binding"]: r["type"] for r in found["resources"]} == descriptors


def test_a_colliding_texture_register_still_displaces_the_probe_buffers(tmp_path):
    # t0 wins over u0 even when the buffers are declared first. The host must reject the displaced buffers.
    probe = probes.build(SAMPLE_LEVEL, "hlsl")
    source = probe.source.replace("register(t4)", "register(t0)")
    rust = runner.translate(source, probe.suffix, "rust", "directx")
    assert "#[spirv(descriptor_set = 0, binding = 0)] obj: &Image!" in rust
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 1)] fin:" in rust
    assert "#[spirv(storage_buffer, descriptor_set = 0, binding = 2)] outp:" in rust
    path = tmp_path / "probe.spvasm"
    path.write_text(runner.translate(source, probe.suffix, "vulkan", "directx"))
    with pytest.raises(
        interface.InterfaceChanged, match=r"slots \[0, 1\], found \[1, 2\]"
    ):
        interface.interface(path, "spirv", 1)


TEXTURE_LOD = feature(
    "textureLod", VEC4, Type.other("sampler2D"), Type("float", (2,)), Type("float")
)
IMAGE_ATOMIC = feature(
    "imageAtomicAdd",
    Type("uint"),
    Type.other("uimage2D"),
    Type("int", (2,)),
    Type("uint"),
)
TEXEL_OFFSET = feature(
    "textureLodOffset",
    VEC4,
    Type.other("sampler2D"),
    Type("float", (2,)),
    Type("float"),
    Param(Type("int", (2,)), "const"),
)
ATOMIC_COUNTER = feature(
    "atomicCounterAdd", Type("uint"), Type.other("atomic_uint"), Type("uint")
)
GATHER_OFFSETS = feature(
    "textureGatherOffsets",
    VEC4,
    Type.other("sampler2D"),
    Type("float", (2,)),
    Param(Type("int", (2,), count=4), "const"),
)


def test_function_probe_declares_the_samplers_and_images_it_passes():
    source = probes.build(TEXTURE_LOD, "glsl").source
    assert "layout(binding = 8) uniform sampler2D u0;" in source
    assert "vec4 r = textureLod(u0, a1, a2);" in source
    image = probes.build(IMAGE_ATOMIC, "glsl").source
    assert "layout(r32ui, binding = 8) uniform uimage2D u0;" in image
    crossgl = probes.build(IMAGE_ATOMIC, "crossgl").source
    assert "        layout(r32ui) uniform uimage2D u0;" in crossgl
    assert "uint r = imageAtomicAdd(u0, a1, a2);" in crossgl


def test_a_glsl_probe_passes_a_shadow_sampler_for_a_depth_comparison():
    shadow = feature(
        "texture", Type("float"), Type.other("sampler2DShadow"), Type("float", (3,))
    )
    source = probes.build(shadow, "glsl").source
    assert "layout(binding = 8) uniform sampler2DShadow u0;" in source
    assert "float r = texture(u0, a1);" in source


def test_a_subpass_input_names_its_input_attachment():
    subpass = feature("subpassLoad", VEC4, Type.other("subpassInput"), stage="fragment")
    source = probes.build(subpass, "glsl").source
    assert (
        "layout(input_attachment_index = 0, binding = 8) uniform subpassInput u0;"
        in source
    )
    assert "vec4 r = subpassLoad(u0);" in source
    crossgl = probes.build(subpass, "crossgl").source
    assert (
        "        layout(input_attachment_index = 0) uniform subpassInput u0;" in crossgl
    )


def test_atomic_counters_use_the_first_atomic_counter_binding():
    source = probes.build(ATOMIC_COUNTER, "glsl").source
    assert "layout(binding = 0) uniform atomic_uint u0;" in source
    assert "uint r = atomicCounterAdd(u0, a1);" in source
    assert (
        "        uniform atomic_uint u0;" in probes.build(
            ATOMIC_COUNTER, "crossgl"
        ).source
    )


def test_constant_vector_arguments_are_zero_vectors():
    source = probes.build(TEXEL_OFFSET, "glsl").source
    assert "textureLodOffset(u0, a1, a2, ivec2(0, 0))" in source


@pytest.mark.parametrize("language", ["slang", "crossgl"])
def test_constant_unsigned_arguments_are_one(language):
    # A cluster size must be a power of two, so zero, the other constants' value, is no valid count or size.
    rotate = feature(
        "WaveClusteredRotate",
        Type("float"),
        Type("float"),
        Type("uint"),
        Param(Type("uint"), "const"),
    )
    source = probes.build(rotate, language).source
    assert "float r = WaveClusteredRotate(a0, a1, 1u);" in source


@pytest.mark.parametrize("language", ["slang", "crossgl"])
def test_compile_time_conditions_are_true(language):
    # A false condition would fail the probe however CrossTL translates the call.
    check = feature(
        "static_assert", VOID, Param(Type("bool"), "condition"), Param(STRING, "const")
    )
    source = probes.build(check, language).source
    assert 'static_assert(true, "");' in source


@pytest.mark.parametrize("language", ["glsl", "crossgl"])
def test_constant_array_arguments_are_local_constants(language):
    source = probes.build(GATHER_OFFSETS, language).source
    zero = "ivec2(0, 0)"
    assert f"const ivec2 a2[4] = ivec2[4]({', '.join([zero] * 4)});" in source
    assert "vec4 r = textureGatherOffsets(u0, a1, a2);" in source


def test_array_arguments_that_need_not_be_constant_stay_untested():
    probe = feature("f", Type("float"), Param(Type("float", count=2)), crossgl="f")
    with pytest.raises(probes.ProbeError, match="array parameters"):
        probes.build(probe, "glsl")


@pytest.mark.skipif(
    not validators.available("glsl"), reason="glslangValidator is not installed"
)
@pytest.mark.parametrize(
    "probe_feature",
    [TEXTURE_LOD, IMAGE_ATOMIC, TEXEL_OFFSET, ATOMIC_COUNTER, GATHER_OFFSETS],
    ids=lambda f: f.name,
)
def test_glsl_texture_and_image_probes_are_valid_glsl(probe_feature):
    probe = probes.build(probe_feature, "glsl")
    verdict = validators.validate("glsl", probe.source)
    assert verdict.accepted, verdict.log


def test_ray_query_is_a_local_variable():
    probe = method("RayQuery", "CommittedRayT", Type("float"))
    source = probes.build(probe, "hlsl").source
    assert (
        "    RayQuery<RAY_FLAG_NONE> obj;\n    float r = obj.CommittedRayT();" in source
    )


def test_method_probe_needs_an_object_it_can_declare():
    with pytest.raises(probes.ProbeError, match="no probe for FutureObject objects"):
        probes.build(method("FutureObject", "IsValid", Type("bool")), "hlsl")
    with pytest.raises(probes.ProbeError, match="no probe for metal Texture2D"):
        probes.build(SAMPLE_LEVEL, "metal")


GATHER_RAW = method(
    "Texture2D",
    "GatherRaw",
    Type("uint", (4,)),
    Type.other("sampler"),
    Type("float", (2,)),
)
FEEDBACK_LEVEL = method(
    "FeedbackTexture2DArray",
    "WriteSamplerFeedbackLevel",
    Type.other("void"),
    Type.other("Texture2DArray"),
    Type.other("sampler"),
    Type("float", (3,)),
    Type("float"),
)


def test_gather_raw_reads_a_uint_texture():
    source = probes.build(GATHER_RAW, "hlsl").source
    assert "Texture2D<uint> obj : register(t4);" in source
    assert "Texture2D<uint> obj;" in probes.build(GATHER_RAW, "crossgl").source


def test_feedback_probe_declares_the_texture_it_records():
    source = probes.build(FEEDBACK_LEVEL, "hlsl").source
    assert (
        "FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIN_MIP> obj : register(u8);" in source
    )
    assert "Texture2DArray<float4> tex : register(t4);" in source
    assert "obj.WriteSamplerFeedbackLevel(tex, smp, a2, a3);" in source


# DXC cannot lower a feedback texture to SPIR-V, so this probe is only checked as DXIL.
@pytest.mark.skipif(not validators.available("hlsl"), reason="dxc is not installed")
def test_feedback_probe_is_valid_hlsl():
    probe = probes.build(FEEDBACK_LEVEL, "hlsl")
    verdict = validators.validate("hlsl", probe.source, entry=probe.entry)
    assert verdict.accepted, verdict.log


HLSL_METHODS = [
    SAMPLE_LEVEL,
    GATHER_RAW,
    method(
        "TextureCUBE",
        "GatherCmp",
        Type("float", (4,)),
        Type.other("sampler_cmp"),
        Type("float", (3,)),
        Type("float"),
    ),
    method(
        "RWByteAddressBuffer",
        "Store2",
        Type.other("void"),
        Type("uint"),
        Type("uint", (2,)),
    ),
    method("StructuredBuffer", "Load", Type("float"), Type("int")),
    # DXC's table names this type Texture2DArrayMS; HLSL spells it Texture2DMSArray.
    method(
        "Texture2DArrayMS", "Load", Type("float", (4,)), Type("int", (3,)), Type("int")
    ),
    method("RayQuery", "CommittedRayT", Type("float")),
    method(
        "RWByteAddressBuffer",
        "InterlockedAdd64",
        Type.other("void"),
        Type("uint"),
        Type("uint64"),
    ),
]


@pytest.mark.skipif(not validators.available("hlsl"), reason="dxc is not installed")
@pytest.mark.parametrize("probe_feature", HLSL_METHODS, ids=lambda f: f.name)
def test_hlsl_method_probes_are_valid_hlsl(probe_feature):
    probe = probes.build(probe_feature, "hlsl")
    verdict = validators.validate("hlsl", probe.source, entry=probe.entry)
    assert verdict.accepted, verdict.log


HIT_OBJECT = Feature(
    "hlsl",
    "method",
    "DxHitObject.GetRayTMin",
    Signature(Type("float"), ()),
    group="DxHitObject",
    crossgl="GetRayTMin",
    spelling="GetRayTMin",
    stage="ray-generation",
)


def test_hit_object_methods_query_a_default_hit_object():
    source = probes.build(HIT_OBJECT, "hlsl").source
    assert '[shader("raygeneration")]' in source
    assert "    dx::HitObject obj;" in source
    assert "float r = obj.GetRayTMin();" in source


@pytest.mark.skipif(not validators.available("hlsl"), reason="dxc is not installed")
def test_hit_object_probe_is_valid_hlsl():
    probe = probes.build(HIT_OBJECT, "hlsl")
    verdict = validators.validate("hlsl", probe.source, HIT_OBJECT.stage, probe.entry)
    assert verdict.accepted, verdict.log


# A baseline only has to lower to SPIR-V, which is all the semantic layer does with it. The DXIL validator rejects a
# ray query baseline because it declares the query without using it.
@pytest.mark.skipif(
    not lowering.can_lower("hlsl"), reason="dxc or spirv-dis is not installed"
)
@pytest.mark.parametrize("probe_feature", HLSL_METHODS, ids=lambda f: f.name)
def test_hlsl_method_baselines_lower_to_spirv(probe_feature):
    probe = probes.build(probe_feature, "hlsl", baseline=True)
    assembly, log = lowering.lower("hlsl", probe.source, probe.entry)
    assert assembly, log


WGSL_SAMPLE_LEVEL = Feature(
    "wgsl",
    "function",
    "textureSampleLevel",
    Signature(
        VEC4,
        (
            Param(Type.other("texture_2d<f32>")),
            Param(Type.other("sampler")),
            Param(Type("float", (2,))),
            Param(Type("float")),
        ),
    ),
    crossgl="textureLod",
    counterpart=TEXTURE_LOD.signature,
)


def test_wgsl_probe_binds_a_texture_and_a_sampler_and_crossgl_calls_the_counterpart():
    source = probes.build(WGSL_SAMPLE_LEVEL, "wgsl").source
    assert "@group(0) @binding(8) var u0: texture_2d<f32>;" in source
    assert "@group(0) @binding(9) var u1: sampler;" in source
    assert "var r: vec4<f32> = textureSampleLevel(u0, u1, a2, a3);" in source
    crossgl = probes.build(WGSL_SAMPLE_LEVEL, "crossgl").source
    assert "uniform sampler2D u0;" in crossgl
    assert "vec4 r = textureLod(u0, a1, a2);" in crossgl


@pytest.mark.skipif(not validators.command("naga"), reason="naga is not installed")
def test_wgsl_texture_probe_is_valid_wgsl():
    probe = probes.build(WGSL_SAMPLE_LEVEL, "wgsl")
    verdict = validators.validate("wgsl", probe.source, entry=probe.entry)
    assert verdict.accepted, verdict.log


def test_a_counterpart_stands_in_for_a_signature_only_in_the_crossgl_probe():
    name, counterpart = prototype("vec3 frexp(vec3, out ivec3)")
    feature = Feature(
        "wgsl", "function", "frexp", None, crossgl=name, counterpart=counterpart
    )
    source = probes.build(feature, "crossgl").source
    assert "ivec3 a1;" in source
    assert "vec3 r = frexp(a0, a1);" in source
    with pytest.raises(probes.ProbeError, match="no signature"):
        probes.build(feature, "wgsl")


def test_hlsl_normalized_storage_probe_keeps_its_format_through_crossgl():
    from .construct_grammar import construct_feature

    feature = construct_feature("hlsl", "unorm-storage-image")
    source = probes.build(feature, "hlsl").source
    assert "RWTexture2D<unorm float4> img : register(u3);" in source
    imported = runner.translate(source, ".hlsl", "cgl", "directx")
    assert "@ format(rgba8)" in imported
    translated = runner.translate(imported, ".cgl", "directx", "cgl")
    assert '[[vk::image_format("rgba8")]]' in translated
    assert "RWTexture2D<unorm float4>" in translated


@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_normalized_storage_probe_compiles_to_a_vulkan_rgba8_image(language):
    from .construct_grammar import construct_feature

    if not lowering.can_lower(language):
        pytest.skip(f"no {language} compiler or spirv-dis")
    feature = construct_feature(language, "unorm-storage-image")
    source = probes.build(feature, language).source
    verdict = validators.validate(language, source)
    assert verdict.accepted, verdict.log
    assert "ignored" not in verdict.log
    assembly, log = lowering.lower(language, source, keep_bindings=True)
    assert assembly, log
    [image] = vulkan_resources.declarations(assembly)
    assert image["type"] == vulkan_resources.STORAGE_IMAGE
    assert image["format"] == "rgba8"


@pytest.mark.parametrize("language", ["metal", "opencl"])
def test_storage_probes_share_source_but_bind_different_images(language):
    from .construct_grammar import construct_feature

    plain = construct_feature(language, "storage-image")
    normalized = construct_feature(language, "unorm-storage-image")
    probe = probes.build(plain, language)
    assert probe.source == probes.build(normalized, language).source
    assert not runner.probe_options(plain)
    code = runner.translate(
        probe.source, probe.suffix, "cgl", language, **runner.probe_options(normalized)
    )
    assert "@rgba8" in code


@pytest.mark.parametrize(
    ("language", "name", "src", "dst"),
    [
        ("metal", "read-write-image", "img", "img"),
        ("opencl", "read-write-image", "img", "img"),
        ("metal", "array-of-images", "img[0]", "img[1]"),
    ],
)
def test_read_write_probe_uses_the_scalar_view_for_both_operations(
    language, name, src, dst
):
    from .construct_grammar import construct_feature

    feature = construct_feature(language, name)
    options = runner.probe_options(feature)
    assert options == {"storage_image_formats": {"img": "r32f"}}
    probe = probes.build(feature, language)
    code = runner.translate(
        probe.source, probe.suffix, "opengl", runner.INPUT_BACKENDS[language], **options
    )
    assert "layout(r32f," in code
    assert f"imageLoad({src}," in code
    assert f"imageStore({dst}," in code


@pytest.mark.parametrize("language", ["hlsl", "metal", "opencl"])
def test_integer_storage_probe_uses_the_single_channel_host_view(language):
    from .construct_grammar import construct_feature

    feature = construct_feature(language, "integer-storage-image")
    assert runner.probe_options(feature) == {"storage_image_formats": {"img": "r32ui"}}
    probe = probes.build(feature, language)
    code = runner.translate(
        probe.source,
        probe.suffix,
        "opengl",
        runner.INPUT_BACKENDS[language],
        **runner.probe_options(feature),
    )
    assert "layout(r32ui," in code
    assert "uimage2D img" in code
    assert "imageStore(img," in code
