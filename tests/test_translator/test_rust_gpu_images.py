"""CrossGL images and samplers in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_images`).

An image is a ``spirv_std::Image!`` entry-point binding and a sampler a ``Sampler``; each CrossGL image built-in is
the spirv-std method that issues the same SPIR-V instruction. A combined sampler is split into an image and a sampler
bound beside it, and a storage image's format becomes part of its type, so helpers that receive it name the same
type. Each program is translated as ``crosstl.translate`` translates it (the CrossGL semantics passes included), and
each generated crate compiles with rust-gpu when it is built.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.codegen.rust_gpu_images import formatless_image_type
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from crosstl.translator.codegen.texture_lod_clamp import TextureLodClampUnsupportedError

from .test_codegen.test_rust_codegen import assert_generated_rust_smoke_compiles


def _kernel(declarations, body, helpers=""):
    return f"""
shader Probe {{
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        {declarations}
        {helpers}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            {body}
        }}
    }}
}}
"""


def _translate(source, tmp_path, format_output=False, suffix=".cgl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=format_output)


def _flat(code):
    return " ".join(code.split())


LOWERINGS = [
    pytest.param(
        "uniform sampler1DArray tex;",
        "outp[i] = textureLod(tex, vec2(0.5, 1.0), 0.0).x;",
        "",
        ["let __lod: f32 = 0.0;", "OpImageSampleExplicitLod", "Lod %lod"],
        id="array-sample-level",
    ),
    pytest.param(
        "uniform sampler1DArray tex;",
        "outp[i] = textureGrad(tex, vec2(0.5, 1.0), 0.25, 0.125).x;",
        "",
        ["let __dx: f32 = 0.25;", "let __dy: f32 = 0.125;", "Grad %dx %dy"],
        id="array-sample-gradients",
    ),
    pytest.param(
        "uniform sampler1DArray tex;",
        "outp[i] = texelFetch(tex, ivec2(0, 1), 0).x;",
        "",
        ["let __lod = (0) as i32;", "OpImageFetch", "Lod %lod"],
        id="array-fetch-level",
    ),
    pytest.param(
        "uniform sampler1D tex;",
        "outp[i] = textureLodOffset(tex, 0.25, 0.0, -2).x;",
        "",
        [
            "let __coordinate: f32 = 0.25;",
            "%offset0 = OpConstant %i32 -2",
            "%coordinate Lod|ConstOffset %lod %offset0",
        ],
        id="scalar-texel-offset",
    ),
    pytest.param(
        "uniform sampler2D tex;",
        "outp[i] = textureOffset(tex, vec2(0.5, 0.5), ivec2(1, 0)).x;",
        "",
        [
            "let __lod: f32 = 0.0;",
            "OpImageSampleExplicitLod",
            "%coordinate Lod|ConstOffset %lod %offset",
        ],
        id="compute-implicit-texel-offset-at-base-level",
    ),
    pytest.param(
        "uniform sampler2DArray tex;",
        "outp[i] = textureGradOffset(tex, vec3(0.25, 0.5, 1.0), vec2(0.25, 0.0), vec2(0.0, 0.25), ivec2(-1, 2)).x;",
        "",
        [
            "let __coordinate: Vec3 = Vec3::new(0.25, 0.5, 1.0);",
            "let __dx: Vec2 = Vec2::new(0.25, 0.0);",
            "%offset0 = OpConstant %i32 -1",
            "%offset1 = OpConstant %i32 2",
            "%offset = OpConstantComposite typeof*{offset_type} %offset0 %offset1",
            "offset_type = in(reg) &IVec2::ZERO",
            "%coordinate Grad|ConstOffset %dx %dy %offset",
        ],
        id="gradients-and-offset-omit-array-layer",
    ),
    pytest.param(
        "uniform sampler3D tex; uniform sampler smp;",
        "outp[i] = textureLodOffset(tex, smp, vec3(0.25, 0.5, 0.0), 1.0, ivec3(1 - 2)).x;",
        "",
        [
            "let __sampler = *smp;",
            "%offset2 = OpConstant %i32 -1",
            "offset_type = in(reg) &IVec3::ZERO",
            "%coordinate Lod|ConstOffset %lod %offset",
        ],
        id="explicit-sampler-splat-offset",
    ),
    pytest.param(
        "uniform sampler2D tex;",
        "outp[i] = textureLod(tex, vec2(0.5, 0.5), 0.0).x;",
        "",
        [
            "#[spirv(descriptor_set = 0, binding = 1)] tex: &Image!(2D, type=f32, sampled)",
            "#[spirv(descriptor_set = 0, binding = 2)] tex_sampler: &Sampler",
            "tex.sample_by_lod(*tex_sampler, Vec2::new(0.5, 0.5), 0.0).x",
        ],
        id="combined-sampler-split",
    ),
    pytest.param(
        "uniform sampler2D tex;",
        "outp[i] = lookup(0.25) * 2.0;",
        "float lookup(float x) { return textureLod(tex, vec2(x, 0.5), 0.0).x; }",
        [
            "lookup(0.25, tex, tex_sampler)",
            "pub fn lookup(x: f32, tex: &Image!(2D, type=f32, sampled), tex_sampler: &Sampler) -> f32",
        ],
        id="helper-captures-texture-and-sampler",
    ),
    pytest.param(
        "uniform sampler2D texs[2];",
        "outp[i] = look(texs[1]);",
        "float look(sampler2D t) { return textureLod(t, vec2(0.5, 0.5), 0.0).x; }",
        [
            "texs: &[Image!(2D, type=f32, sampled); 2]",
            "texs_sampler: &Sampler",
            "pub fn look(t: &Image!(2D, type=f32, sampled), t_sampler: &Sampler) -> f32",
            "t.sample_by_lod(*t_sampler, Vec2::new(0.5, 0.5), 0.0).x",
        ],
        id="texture-array-element-argument",
    ),
    pytest.param(
        "uniform texture2D texa; uniform texture2D texb; uniform sampler smp;",
        "outp[i] = textureLod(texa, smp, vec2(0.5, 0.5), 0.0).x + textureLod(texb, smp, vec2(0.5, 0.5), 0.0).y;",
        "",
        [
            "smp: &Sampler",
            "texa.sample_by_lod(*smp, Vec2::new(0.5, 0.5), 0.0).x",
            "texb.sample_by_lod(*smp, Vec2::new(0.5, 0.5), 0.0).y",
        ],
        id="shared-separate-sampler",
    ),
    pytest.param(
        "uniform texture2D tex; uniform sampler smps[2];",
        "outp[i] = look(tex, smps[1]);",
        "float look(texture2D t, sampler s) { return textureLod(t, s, vec2(0.5, 0.5), 0.0).x; }",
        [
            "smps: &[Sampler; 2]",
            "pub fn look(t: &Image!(2D, type=f32, sampled), s: &Sampler) -> f32",
        ],
        id="sampler-array-element-argument",
    ),
    pytest.param(
        "uniform samplerCube tex;",
        "outp[i] = textureLod(tex, vec3(0.5, 0.5, 1.0), 0.0).x;",
        "",
        [
            "tex: &Image!(cube, type=f32, sampled)",
            "tex.sample_by_lod(*tex_sampler, Vec3::new(0.5, 0.5, 1.0), 0.0)",
        ],
        id="cube",
    ),
    pytest.param(
        # GLSL 4.60 section 8.9: outside a fragment shader an implicit-LOD sample reads the base level, and SPIR-V
        # allows ImplicitLod instructions only in the Fragment execution model.
        "uniform sampler2D tex;",
        "outp[i] = texture(tex, vec2(0.5, 0.5)).x;",
        "",
        ["tex.sample_by_lod(*tex_sampler, Vec2::new(0.5, 0.5), 0.0).x"],
        id="compute-sample-reads-base-level",
    ),
    pytest.param(
        "uniform sampler2DShadow tex;",
        "outp[i] = texture(tex, vec3(0.5, 0.5, 0.25));",
        "",
        [
            "tex: &Image!(2D, type=f32, sampled, depth)",
            "tex.sample_depth_reference_by_lod(*tex_sampler, Vec2::new(0.5, 0.5), 0.25, 0.0)",
        ],
        id="shadow-depth-reference",
    ),
    pytest.param(
        "uniform sampler2D tex;",
        "outp[i] = textureGather(tex, vec2(0.5, 0.5), 1).y;",
        "",
        ["tex.gather(*tex_sampler, Vec2::new(0.5, 0.5), 1).y"],
        id="gather-constant-component",
    ),
    pytest.param(
        "uniform sampler2D tex;",
        "ivec2 s = textureSize(tex, 0); outp[i] = texelFetch(tex, s - ivec2(1, 1), 0).x;",
        "",
        [
            "tex.query_size_lod::<UVec2>((0) as u32).as_ivec2()",
            "tex.fetch_with_lod(",
        ],
        id="fetch-and-size-without-sampler",
    ),
    pytest.param(
        "layout(rgba32f) uniform image2DMS img;",
        "outp[i] = float(imageSamples(img));",
        "",
        [
            "img: &Image!(2D, format=rgba32f, sampled=false, multisampled)",
            "img.query_samples()",
        ],
        id="multisampled-storage-image-samples",
    ),
    pytest.param(
        "layout(rgba32f) uniform image2D img;",
        "imageStore(img, ivec2(0, 0), vec4(1.0, 2.0, 3.0, 4.0)); ivec2 s = imageSize(img); outp[i] = float(s.y);",
        "",
        [
            "img: &Image!(2D, format=rgba32f, sampled=false)",
            "unsafe { img.write(IVec2::new(0, 0), Vec4::new(1.0, 2.0, 3.0, 4.0)) }",
            "img.query_size::<UVec2>().as_ivec2()",
        ],
        id="storage-image-store-and-size",
    ),
    pytest.param(
        # GLSL 4.60 section 8.12: imageLoad fills the components a format lacks with 0, and alpha with 1.
        "layout(r32f) uniform image2D img;",
        "outp[i] = imageLoad(img, ivec2(0, 0)).w;",
        "",
        [
            "{ let __t: f32 = img.read(IVec2::new(0, 0)); Vec4::new(__t, 0.0, 0.0, 1.0) }.w"
        ],
        id="one-component-load-widens",
    ),
    pytest.param(
        "layout(rg32f) uniform image2D img;",
        "imageStore(img, ivec2(0, 0), vec4(1.0, 2.0, 3.0, 4.0)); outp[i] = 0.0;",
        "",
        [
            "unsafe { img.write(IVec2::new(0, 0), (Vec4::new(1.0, 2.0, 3.0, 4.0)).xy()) }"
        ],
        id="two-component-store-narrows",
    ),
    pytest.param(
        "layout(r32ui) uniform uimage2D img;",
        "imageStore(img, ivec2(0, 0), uvec4(i)); outp[i] = float(imageLoad(img, ivec2(0, 0)).x);",
        "",
        [
            "img: &Image!(2D, format=r32ui, sampled=false)",
            "{ let __t: u32 = img.read(IVec2::new(0, 0)); UVec4::new(__t, 0, 0, 1) }.x",
        ],
        id="unsigned-storage-image",
    ),
    pytest.param(
        "layout(rgba32f) uniform image2DArray img;",
        "imageStore(img, ivec3(0, 0, 1), vec4(1.0)); outp[i] = 0.0;",
        "",
        [
            "img: &Image!(2D, format=rgba32f, sampled=false, arrayed)",
            "img.write(IVec3::new(0, 0, 1),",
        ],
        id="arrayed-storage-image",
    ),
    pytest.param(
        "layout(rgba32f) uniform image2D img;",
        "put(img); outp[i] = 0.0;",
        "void put(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); }",
        ["pub fn put(dst: &Image!(2D, format=rgba32f, sampled=false)) -> ()"],
        id="helper-parameter-takes-the-argument-format",
    ),
    pytest.param(
        "layout(r32f) uniform image2D img;",
        "outer(img); outp[i] = 0.0;",
        "void inner(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); } void outer(image2D d) { inner(d); }",
        [
            "pub fn inner(dst: &Image!(2D, format=r32f, sampled=false)) -> ()",
            "pub fn outer(d: &Image!(2D, format=r32f, sampled=false)) -> ()",
        ],
        id="format-passes-through-helpers",
    ),
    pytest.param(
        "layout(rgba8) uniform image2D imgs[2];",
        "put(imgs[1]); outp[i] = imageLoad(imgs[0], ivec2(0, 0)).x;",
        "void put(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); }",
        [
            "imgs: &[Image!(2D, format=rgba8, sampled=false); 2]",
            "put(&imgs[",
            "pub fn put(dst: &Image!(2D, format=rgba8, sampled=false)) -> ()",
        ],
        id="image-array-element-argument",
    ),
    pytest.param(
        "uniform image2D img; uniform uimage3D counts;",
        "put(img); imageStore(counts, ivec3(0, 0, 0), uvec4(1u)); outp[i] = imageLoad(img, ivec2(0, 0)).x;",
        "void put(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); }",
        [
            "img: &Image!(2D, type=f32, sampled=false)",
            "counts: &Image!(3D, type=u32, sampled=false)",
            "pub fn put(dst: &Image!(2D, type=f32, sampled=false)) -> ()",
            "outp[i as usize] = img.read(IVec2::new(0, 0)).x;",
        ],
        id="images-without-a-format",
    ),
]


@pytest.mark.parametrize("declarations, body, helpers, expected", LOWERINGS)
def test_images_lower_to_spirv_std_bindings_and_methods(
    declarations, body, helpers, expected, tmp_path
):
    source = _kernel(declarations, body, helpers)
    flat = _flat(_translate(source, tmp_path))
    assert "use spirv_std::Image;" in flat
    for text in expected:
        assert _flat(text) in flat, text
    assert_generated_rust_smoke_compiles(
        _translate(source, tmp_path, format_output=True), tmp_path
    )


def _comparison_fragment(texture, expression):
    return f"""
shader Probe {{
    fragment {{
        uniform {texture} tex;
        vec4 main(vec4 p @ gl_FragCoord) @ gl_FragColor {{
            return vec4({expression});
        }}
    }}
}}
"""


@pytest.mark.parametrize(
    "expression, method",
    [
        ("texture(tex, p.xyz, p.w)", "sample_depth_reference_with"),
        (
            "textureProj(tex, p, p.w)",
            "sample_depth_reference_with_project_coordinate_with",
        ),
    ],
)
def test_biased_depth_comparisons_keep_the_reference_and_bias(
    tmp_path, expression, method
):
    source = _comparison_fragment("sampler2DShadow", expression)
    code = _translate(source, tmp_path)
    assert "use spirv_std::image::ImageWithMethods;" in code
    assert f"tex.{method}(*tex_sampler," in code
    assert code.count("spirv_std::image::sample_with::bias(p.w)") == 1
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_biased_array_comparison_uses_a_typed_spirv_bias_operand(tmp_path):
    source = _comparison_fragment(
        "sampler1DArrayShadow", "textureCompare(tex, p.xy, 0.25, 0.125)"
    )
    code = _translate(source, tmp_path)
    assert "let __dref: f32 = 0.25;" in code
    assert "let __bias: f32 = 0.125;" in code
    assert "OpImageSampleDrefImplicitLod" in code
    assert "%coordinate %dref Bias %bias" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "expression, error",
    [
        (
            "textureCompareOffset(tex, p.xy, p.z, ivec2(0, 1), p.w)",
            RustLoweringRefused,
        ),
        (
            "textureCompareClamp(tex, p.xy, p.z, 1.0, p.w)",
            TextureLodClampUnsupportedError,
        ),
    ],
)
def test_biased_comparisons_never_drop_an_offset_or_clamp(tmp_path, expression, error):
    source = _comparison_fragment("sampler2DShadow", expression)
    with pytest.raises(error):
        _translate(source, tmp_path)


def test_fragment_samples_keep_their_implicit_level_of_detail(tmp_path):
    source = """
shader Probe {
    struct FragmentOutput {
        vec4 color;
    }
    fragment {
        uniform sampler2D tex;
        uniform sampler2DShadow depth;
        FragmentOutput main() {
            FragmentOutput result;
            float lit = texture(depth, vec3(0.5, 0.5, 0.25));
            result.color = texture(tex, vec2(0.5, 0.5)) * lit;
            return result;
        }
    }
}
"""
    flat = _flat(_translate(source, tmp_path))
    assert "tex.sample(*tex_sampler, Vec2::new(0.5, 0.5))" in flat
    assert (
        "depth.sample_depth_reference(*depth_sampler, Vec2::new(0.5, 0.5), 0.25)"
        in flat
    )
    assert_generated_rust_smoke_compiles(
        _translate(source, tmp_path, format_output=True), tmp_path
    )


def test_fragment_offsets_preserve_implicit_level_and_optional_bias(tmp_path):
    source = """
shader Probe {
    struct FragmentOutput { vec4 color; }
    fragment {
        uniform sampler2D tex;
        FragmentOutput main() {
            FragmentOutput result;
            vec2 uv = vec2(0.5, 0.25);
            vec4 a = textureOffset(tex, uv, ivec2(-1, 2));
            vec4 b = textureOffset(tex, uv, ivec2(0, -2), 0.5);
            result.color = a + b;
            return result;
        }
    }
}
"""
    flat = _flat(_translate(source, tmp_path))
    assert flat.count("OpImageSampleImplicitLod") == 2
    assert "%coordinate ConstOffset %offset" in flat
    assert "let __bias: f32 = 0.5;" in flat
    assert "%coordinate Bias|ConstOffset %bias %offset" in flat
    assert_generated_rust_smoke_compiles(
        _translate(source, tmp_path, format_output=True), tmp_path
    )


@pytest.mark.parametrize(
    "declarations, body, helpers, message",
    [
        pytest.param(
            "uniform sampler2D tex;",
            "outp[i] = textureLodOffset(tex, vec2(0.5, 0.5), 0.0, ivec2(int(i), 0)).x;",
            "",
            "'textureLodOffset' reads with a texel offset, and spirv-std's image operands have no Offset",
            id="dynamic-texel-offset",
        ),
        pytest.param(
            "uniform sampler2DArray tex;",
            "outp[i] = textureLodOffset(tex, vec3(0.5, 0.5, 0.0), 0.0, ivec3(1, 0, 1)).x;",
            "",
            "'textureLodOffset' reads with a texel offset",
            id="offset-must-not-include-array-layer",
        ),
        pytest.param(
            "layout(r32f) uniform image2D a; layout(rgba32f) uniform image2D b;",
            "put(a); put(b); outp[i] = 0.0;",
            "void put(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); }",
            "storage image parameter 'dst' of 'put' receives images of the formats r32f, rgba32f, and a rust-gpu",
            id="helper-parameter-with-two-formats",
        ),
        pytest.param(
            "layout(r32f) uniform image2D a; uniform image2D b;",
            "put(a); put(b); outp[i] = 0.0;",
            "void put(image2D dst) { imageStore(dst, ivec2(0, 0), vec4(1.0)); }",
            "storage image parameter 'dst' of 'put' receives images of the formats r32f, and one without a format",
            id="helper-parameter-with-and-without-a-format",
        ),
        pytest.param(
            "uniform sampler2D texs[2][2];",
            "outp[i] = textureLod(texs[1][0], vec2(0.5, 0.5), 0.0).x;",
            "",
            "'texs' is an array of resource arrays, which rust-gpu does not bind",
            id="array-of-arrays",
        ),
        pytest.param(
            "uniform sampler2D tex;",
            "int c = int(i); outp[i] = textureGather(tex, vec2(0.5, 0.5), c).y;",
            "",
            "'textureGather' has no spirv-std method for these operands",
            id="gather-variable-component",
        ),
        pytest.param(
            "uniform sampler2DShadow tex;",
            "outp[i] = textureGatherCompare(tex, vec2(0.5, 0.5), 0.5).x;",
            "",
            r"'textureGatherCompare' has no spirv-std method \(OpImageDrefGather\)",
            id="gather-compare",
        ),
        pytest.param(
            "layout(rgba32f) uniform image2DMS img;",
            "outp[i] = imageLoad(img, ivec2(0, 0), 0).x;",
            "",
            "'imageLoad' has no spirv-std method for these operands",
            id="multisampled-storage-load",
        ),
    ],
)
def test_images_rust_gpu_cannot_express_are_refused(
    declarations, body, helpers, message, tmp_path
):
    with pytest.raises(RustLoweringRefused, match=message):
        _translate(_kernel(declarations, body, helpers), tmp_path)


def test_only_valid_storage_formats_are_stripped_from_image_types():
    assert formatless_image_type("imageBuffer<unknown>") == "imageBuffer"
    assert formatless_image_type("uimageBuffer<r32ui>") == "uimageBuffer"
    for invalid in (
        "imageBuffer<bogus>",
        "imageBuffer<r32ui>",
        "samplerBuffer<unknown>",
    ):
        assert formatless_image_type(invalid) is None


@pytest.mark.parametrize(
    "suffix, declarations, binding",
    [
        (
            ".hlsl",
            """
RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float4> outp : register(u1);
RWBuffer<float4> img : register(u3);
""",
            3,
        ),
        (
            ".slang",
            """
RWStructuredBuffer<float> fin;
RWStructuredBuffer<float4> outp;
RWBuffer<float4> img;
[shader("compute")]
""",
            2,
        ),
    ],
)
def test_typed_texel_buffer_store_and_load_keep_their_index_and_binding(
    tmp_path, suffix, declarations, binding
):
    source = declarations + """
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    img[int(i)] = float4(fin[i], 1.0, 2.0, 3.0);
    outp[i] = img.Load(int(i));
}
"""
    code = _translate(source, tmp_path, suffix=suffix)
    flat = _flat(code)
    assert (
        f"binding = {binding})] img: &Image!(buffer, type=f32, sampled=false)" in flat
    )
    assert "img.write((i as i32), Vec4::new(fin[i as usize], 1.0, 2.0, 3.0))" in flat
    assert "outp[i as usize] = img.read((i as i32))" in flat
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_hlsl_storage_image_queries_return_texel_count_width_and_layers(tmp_path):
    source = """
RWStructuredBuffer<uint4> outp : register(u0);
RWBuffer<float4> buf : register(u3);
RWTexture1DArray<float4> tex : register(u8);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint count;
    uint width;
    uint layers;
    buf.GetDimensions(count);
    tex.GetDimensions(width, layers);
    outp[id.x] = uint4(count, width, layers, id.x);
}
"""
    code = _translate(source, tmp_path, suffix=".hlsl")
    flat = _flat(code)
    assert "buf.query_size::<u32>()" in flat
    assert "tex.query_size::<UVec2>().as_ivec2().x" in flat
    assert "tex.query_size::<UVec2>().as_ivec2().y" in flat
    assert "UVec4::new(count, width, layers, id.x)" in flat
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize("prefix, scalar", [("", "f32"), ("i", "i32"), ("u", "u32")])
def test_uniform_subpass_input_is_a_typed_image_with_a_constant_coordinate(
    tmp_path, prefix, scalar
):
    source = f"""
shader Probe {{
    struct FragmentOutput {{ vec4 color; }}
    fragment {{
        buffer {prefix}vec4* values;
        layout(input_attachment_index = 3, set = 2, binding = 5) uniform {prefix}subpassInput __subpass_result;
        FragmentOutput main() {{
            FragmentOutput output;
            values[0] = subpassLoad(__subpass_result);
            output.color = vec4(0.0);
            return output;
        }}
    }}
}}
"""
    code = _translate(source, tmp_path)
    assert "input_attachment_index = 3, descriptor_set = 2, binding = 5" in code
    assert f"__subpass_result: &Image!(subpass, type={scalar}, sampled=false)" in code
    assert "let mut __subpass_result_ =" in code
    assert "image = in(reg) __subpass_result," in code
    assert code.count("OpImageRead") == 1
    assert "OpConstantNull typeof*{coord}" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)
