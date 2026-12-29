"""Rust input declares the resource parameters of rust-gpu entry points beside their stage.

rust-gpu passes workgroup memory, textures, samplers, uniform values, push constants and specialization constants
to an entry point as parameters; CrossGL declares them in the stage or the program, where every generator binds
them. Each case imports a rust-gpu kernel to CrossGL, checks the declaration and its bindings, and writes the
CrossGL back to Rust, which is compiled with rust-gpu when a build is configured (``CROSSTL_COVERAGE_RUST_GPU``).
"""

from __future__ import annotations

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)
from tests.test_translator.test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
)

PRELUDE = """#![no_std]
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::spirv;
use spirv_std::{Image, Sampler};
"""

PARAMS = """
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Params {
    scale: f32,
    bias: f32,
}
"""


def kernel(params: str, body: str, items: str = "") -> str:
    return (
        PRELUDE
        + items
        + """
#[spirv(compute(threads(64)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
"""
        + params
        + """
) {
    let i = id.x as usize;
"""
        + body
        + "\n}\n"
    )


def stage_main(crossgl: str) -> str:
    """The parameter list of the stage's ``main``."""
    line = next(line for line in crossgl.splitlines() if "void main(" in line)
    return line[line.index("(") : line.rindex(")")]


def test_workgroup_memory_is_shared_stage_memory(tmp_path):
    source = kernel(
        "    #[spirv(workgroup)] tile: &mut [f32; 64],",
        """    tile[id.x as usize] = fin[i];
    workgroup_memory_barrier_with_group_sync();
    outp[i] = tile[63 - id.x as usize];""",
    )
    crossgl, rust = round_trip(source, tmp_path)
    assert "shared float tile[64];" in crossgl
    assert "tile" not in stage_main(crossgl)
    assert "workgroupBarrier();" in crossgl
    assert "#[spirv(workgroup)]" in rust


def test_sampled_texture_and_sampler_keep_their_bindings(tmp_path):
    source = kernel(
        """    #[spirv(descriptor_set = 0, binding = 3)] tex: &Image!(2D, type=f32, sampled),
    #[spirv(descriptor_set = 0, binding = 4)] sampler: &Sampler,""",
        """    let c: Vec4 = tex.sample_by_lod(*sampler, Vec2::new(fin[i], 0.5), 0.0);
    outp[i] = c.x;""",
    )
    crossgl, rust = round_trip(source, tmp_path)
    assert "texture2D tex @ set(0) @ binding(3);" in crossgl
    assert "sampler sampler_ @ set(0) @ binding(4);" in crossgl
    assert "textureLod(tex, sampler_, vec2(fin[i], 0.5), 0.0)" in crossgl
    assert "tex" not in stage_main(crossgl)
    assert "binding = 3" in rust and "binding = 4" in rust


@pytest.mark.parametrize(
    ("scalar", "vector", "texture"),
    [("i32", "IVec4", "itexture2D"), ("u32", "UVec4", "utexture2D")],
)
def test_integer_images_fetch_and_query_like_float_textures(scalar, vector, texture):
    source = kernel(
        f"    #[spirv(descriptor_set = 0, binding = 3)] tex: &Image!(2D, type={scalar}, sampled),",
        f"""    let color: {vector} = tex.fetch_with_lod(IVec2::new(0, 0), 0);
    let size: UVec2 = tex.query_size_lod(0);
    outp[i] = color.x as f32 + size.x as f32;""",
    )
    crossgl = translate(source, "cgl")
    assert f"{texture} tex @ set(0) @ binding(3);" in crossgl
    assert "texelFetch(tex, ivec2(0, 0), 0)" in crossgl
    assert "textureSize(tex, 0)" in crossgl


def test_storage_image_keeps_its_format(tmp_path):
    source = kernel(
        "    #[spirv(descriptor_set = 1, binding = 2)] img: &Image!(2D, format = rgba32f, sampled = false),",
        """    let c: Vec4 = img.read(UVec2::new(id.x, 0));
    unsafe { img.write(UVec2::new(id.x, 0), c * 2.0); }
    outp[i] = c.x;""",
    )
    crossgl, rust = round_trip(source, tmp_path)
    assert "image2D img @ rgba32f @ set(1) @ binding(2);" in crossgl
    assert "imageLoad(img, uvec2(id.x, 0))" in crossgl
    assert "imageStore(img, uvec2(id.x, 0), (c * 2.0));" in crossgl
    assert "format=rgba32f, sampled=false" in rust


@pytest.mark.parametrize(
    ("image_type", "texel_type", "declaration", "read", "store"),
    [
        # r32f texels are one f32 (spirv-std Image! macro: the format's component count).
        (
            "Image!(2D, format = r32f, sampled = false)",
            "f32",
            "image2D img @ r32f",
            "imageLoad(img, uvec2(id.x, 0)).x",
            "imageStore(img, uvec2(id.x, 0), vec4((c * 2.0)));",
        ),
        (
            "Image!(2D, format = rg32f, sampled = false)",
            "Vec2",
            "image2D img @ rg32f",
            "imageLoad(img, uvec2(id.x, 0)).xy",
            "imageStore(img, uvec2(id.x, 0), vec4((c * 2.0), 0.0, 0.0));",
        ),
        (
            "Image!(2D, format = r32ui, sampled = false)",
            "u32",
            "uimage2D img @ r32ui",
            "imageLoad(img, uvec2(id.x, 0)).x",
            "imageStore(img, uvec2(id.x, 0), uvec4((c * 2)));",
        ),
    ],
)
def test_storage_image_texels_take_the_format_width(
    image_type, texel_type, declaration, read, store, tmp_path
):
    two = "2" if texel_type == "u32" else "2.0"
    first = "c" if texel_type in ("f32", "u32") else "c.x"
    value = f"{first} as f32" if texel_type == "u32" else first
    source = kernel(
        f"    #[spirv(descriptor_set = 1, binding = 2)] img: &{image_type},",
        f"""    let c: {texel_type} = img.read(UVec2::new(id.x, 0));
    unsafe {{ img.write(UVec2::new(id.x, 0), c * {two}); }}
    outp[i] = {value};""",
    )
    crossgl, rust = round_trip(source, tmp_path)
    assert f"{declaration} @ set(1) @ binding(2);" in crossgl
    assert read in crossgl
    assert store in crossgl
    assert "img.read(" in rust and "img.write(" in rust


@pytest.mark.parametrize(
    "element_alias,array_alias",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_storage_image_array_preserves_its_element_and_binding(
    element_alias, array_alias
):
    image = "Image!(2D, format = r32f, sampled = false)"
    items = ""
    if element_alias:
        items += f"type Pixel = {image};\n"
        image = "Pixel"
    array = f"[{image}; 2]"
    if array_alias:
        items += f"type Views = {array};\n"
        array = "Views"
    source = kernel(
        f"    #[spirv(descriptor_set = 0, binding = 3)] img: &{array},",
        """    let v: f32 = img[0].read(UVec2::new(0, 0));
    unsafe { img[1].write(UVec2::new(0, 0), v + fin[i]); }
    outp[i] = v;""",
        items=items,
    )
    crossgl = translate(source, "cgl")
    assert "image2D img[2] @ r32f @ set(0) @ binding(3);" in crossgl
    assert "imageLoad(img[0], uvec2(0, 0)).x" in crossgl
    assert "imageStore(img[1], uvec2(0, 0), vec4((v + fin[i])))" in crossgl
    es = translate(source, "gles")
    assert "layout(r32f, binding = 3) uniform image2D img[2];" in es
    assert es.count("binding = 3") == 1
    assert "imageLoad(img[0]" in es and "imageStore(img[1]" in es
    rust = translate(crossgl, "rust", ".cgl")
    assert "img: &[Image!(2D, format=r32f, sampled=false); 2]" in rust


@pytest.mark.parametrize("fmt,kind", [("r32ui", "uimage2D"), ("r32i", "iimage2D")])
def test_integer_descriptor_arrays_do_not_default_to_four_components(fmt, kind):
    source = kernel(
        f"    #[spirv(descriptor_set = 0, binding = 3)] img: &[Image!(2D, format = {fmt}, sampled = false); 2],",
        "    outp[i] = img[1].read(UVec2::new(0, 0)) as f32;",
    )
    assert f"{kind} img[2] @ {fmt} @ set(0) @ binding(3);" in translate(source, "cgl")
    assert f"layout({fmt}, binding = 3)" in translate(source, "gles")


def test_sampled_texture_with_one_component_narrows_its_sample(tmp_path):
    source = kernel(
        """    #[spirv(descriptor_set = 0, binding = 3)] tex: &Image!(2D, type=f32, sampled, components = 1),
    #[spirv(descriptor_set = 0, binding = 4)] sampler: &Sampler,""",
        """    let c: f32 = tex.sample_by_lod(*sampler, Vec2::new(fin[i], 0.5), 0.0);
    outp[i] = c;""",
    )
    crossgl = translate(source, "cgl")
    assert "textureLod(tex, sampler_, vec2(fin[i], 0.5), 0.0).x" in crossgl


@pytest.mark.parametrize(
    ("attribute", "declaration"),
    [
        (
            "uniform, descriptor_set = 0, binding = 3",
            "uniform Params pc @ set(0) @ binding(3);",
        ),
        ("push_constant", "uniform Params pc @ push_constant;"),
    ],
)
def test_uniform_and_push_constant_values_are_stage_uniforms(
    attribute, declaration, tmp_path
):
    source = kernel(
        f"    #[spirv({attribute})] pc: &Params,",
        "    outp[i] = fin[i] * pc.scale + pc.bias;",
        items=PARAMS,
    )
    crossgl, rust = round_trip(source, tmp_path)
    assert declaration in crossgl
    assert "((fin[i] * pc.scale) + pc.bias)" in crossgl
    assert "pc" not in stage_main(crossgl)
    expected = "push_constant" if attribute == "push_constant" else "uniform"
    assert f"#[spirv({expected}" in rust


def test_specialization_constant_is_a_program_constant(tmp_path):
    source = kernel(
        "    #[spirv(spec_constant(id = 7, default = 3))] count: u32,",
        "    outp[i] = fin[i] * count as f32;",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "const uint count @ constant_id(7) = 3u;" in crossgl
    assert crossgl.index("constant_id(7)") < crossgl.index("compute probe")
    assert "count" not in stage_main(crossgl)


def test_specialization_constant_default_is_zero():
    source = kernel(
        "    #[spirv(spec_constant(id = 2))] count: u32,",
        "    outp[i] = fin[i] + count as f32;",
    )
    assert "const uint count @ constant_id(2) = 0u;" in translate(source, "cgl")


def test_memory_barriers_with_group_sync_are_fence_barrier_fence():
    source = kernel(
        "",
        """    outp[i] = fin[i];
    device_memory_barrier_with_group_sync();
    all_memory_barrier();""",
    )
    crossgl = translate(source, "cgl")
    body = [line.strip() for line in crossgl.splitlines() if "Barrier()" in line]
    assert body == [
        "deviceMemoryBarrier();",
        "workgroupExecutionBarrier();",
        "deviceMemoryBarrier();",
        "allMemoryBarrier();",
    ]


def test_workgroup_memory_passed_to_a_generic_helper_is_refused():
    source = kernel(
        "    #[spirv(workgroup)] tile: &mut [f32; 64],",
        "    tile[0] = fin[i];\n    outp[i] = first(tile);",
        items="fn first<const N: usize>(t: &mut [f32; N]) -> f32 {\n    t[0]\n}\n",
    )
    with pytest.raises(
        RustImportRefused, match="workgroup memory 'tile' passed to 'first_64'"
    ):
        translate(source, "cgl")


def test_rust_output_declares_the_imported_stage_resources(tmp_path):
    # What the importer writes for rust-gpu entry parameters, written back as entry parameters: a stage-scope
    # specialization constant, an array of textures (one Vulkan binding for the whole array), the sub-group
    # built-ins and an execution-only barrier.
    crossgl = """shader main {
    compute probe {
        const uint count @ constant_id(5) = 3u;
        sampler2D texs[4] @ set(0) @ binding(3);
        sampler smp @ set(0) @ binding(4);
        void main(uvec3 id @ gl_GlobalInvocationID, uint lane @ gl_SubgroupInvocationID, uint size @ gl_SubgroupSize, uint sg @ gl_SubgroupID, uint nsg @ gl_NumSubgroups, StructuredBuffer<float> fin @ set(0) @ binding(0), RWStructuredBuffer<float> outp @ set(0) @ binding(1)) @numthreads(64, 1, 1) {
            uint i = id.x;
            workgroupExecutionBarrier();
            vec4 c = textureLod(texs[1], smp, vec2(fin[i], 0.5), 0.0);
            outp[i] = c.x + float(count + lane + size + sg + nsg);
        }
    }
}
"""
    rust = translate(crossgl, "rust", ".cgl")
    assert "#[spirv(spec_constant(id = 5, default = 3))] count: u32" in rust
    assert (
        "#[spirv(descriptor_set = 0, binding = 3)] texs: &[Image!(2D, type=f32, sampled); 4]"
        in rust
    )
    assert "#[spirv(descriptor_set = 0, binding = 4)] smp: &Sampler" in rust
    for builtin in (
        "subgroup_local_invocation_id",
        "subgroup_size",
        "subgroup_id",
        "num_subgroups",
    ):
        assert f"#[spirv({builtin})]" in rust
    assert (
        "control_barrier::<{ spirv_std::memory::Scope::Workgroup as u32 }, "
        "{ spirv_std::memory::Scope::Workgroup as u32 }, { spirv_std::memory::Semantics::NONE.bits() }>()"
    ) in rust
    assert_generated_rust_smoke_compiles(rust, tmp_path)
