"""Programs whose names or type aliases stood in the way of a translation."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

MEMBER_NAMED_LAMBDA = """
struct Config { int width; bool wrap; };
__global__ void run(int* out, const int* given) {
    Config config = {given[0], given[1] != 0};
    auto wrap = [&](int v, int n) -> int {
        return config.wrap ? ((v % n) + n) % n : max(v, 0);
    };
    out[threadIdx.x] = wrap((int)threadIdx.x - 2, config.width);
}
"""

ALIASED_ARGUMENTS = """
typedef unsigned int word;
typedef float real;
typedef float3 point;
struct Params { real weights[3]; point origin; word count; };
__global__ void run(float* out, real scale, point p, Params params, word last) {
    out[0] = scale + p.y;
    out[1] = params.weights[2] + params.origin.z;
    out[2] = (float)(params.count + last);
}
"""

MIXED_TEMPLATES = """
template <typename T> __device__ T lerp(T a, T b, float t) { return a + (b - a) * t; }
template <typename T> __device__ T ramp(T a, int k) {
    T r = a;
    for (int i = 0; i < k; i++) r = r + i;
    return r;
}
__global__ void run(float* out, const unsigned int* words) {
    out[0] = lerp<float>(words[0], words[1], 0.5f);
    out[1] = ramp(3, 3);
    out[2] = ramp(1.5f, 3);
}
"""

OWN_VARIANTS = """
use spirv_std::{glam::UVec3, spirv};
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Tone { None = 0, Fast = 1, Best = 4 }
impl Tone {
    const DEFAULT: Self = Self::Best;
    fn from_u32(v: u32) -> Self {
        match v { 1 => Self::Fast, 2 => Self::Best, _ => Self::None }
    }
    fn next(self) -> Self { if self == Self::None { Self::Fast } else { Self::DEFAULT } }
    fn is_best(&self) -> bool { matches!(self, Self::Best) }
}
#[spirv(compute(threads(4)))]
pub fn run(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [u32],
) {
    let tone = Tone::from_u32(id.x);
    let mut v = tone as u32 * 100 + tone.next() as u32 * 10;
    if tone.is_best() { v += 1; }
    out[id.x as usize] = v;
}
"""

TEXEL_METHODS = """
use spirv_std::{glam::{Vec4, Vec4Swizzles, UVec4}, image::Image2d, spirv, Image, Sampler};
#[spirv(fragment)]
pub fn main_fs(
    #[spirv(frag_coord)] at: Vec4,
    #[spirv(descriptor_set = 0, binding = 0)] colours: &Image2d,
    #[spirv(descriptor_set = 0, binding = 1)] state: &Sampler,
    #[spirv(descriptor_set = 0, binding = 2)] ids: &Image!(2D, format = rg32ui, sampled = false),
    out: &mut Vec4,
) {
    let c = colours.sample(*state, at.xy()).truncate();
    let scaled = colours.sample(*state, at.xy()) * 2.0;
    let id = ids.read(at.xy().as_uvec2());
    let [r, g, b] = (c * scaled.truncate()).to_array();
    *out = Vec4::new(r, g, b, id.as_vec2().length());
}
"""


IMAGE_AND_BITS = """
__kernel void fill(__write_only image2d_t image) {
    write_imagef(image, (int2)(get_global_id(0), 0), (float4)(1.0f));
}
__kernel void count(__global const ulong* n, __global uint* out) {
    size_t i = get_global_id(0);
    out[i] = (uint)popcount(n[i]) + (uint)clz(n[i]);
}
"""


def test_functions_beside_a_storage_image_pass_expressions(tmp_path):
    path = tmp_path / "run.cl"
    path.write_text(IMAGE_AND_BITS)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "countOneBits" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_lambda_may_be_named_like_a_member(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        MEMBER_NAMED_LAMBDA,
        target,
        [("i", [0] * 4), ("i", [5, 1])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [4, 1, 1]},
    )
    assert out == [3, 4, 0, 1]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_templates_mix_their_type_with_numbers(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        MIXED_TEMPLATES,
        target,
        [("f", [0.0] * 3), ("I", [10, 20])],
        1,
        suffix=".cu",
    )
    assert out == [15.0, 6.0, 4.5]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_enum_names_its_own_variants(tmp_path, target):
    (out,) = kernel_values(
        tmp_path, OWN_VARIANTS, target, [("I", [0] * 4)], 1, suffix=".rs"
    )
    assert out == [10, 140, 441, 10]


@pytest.mark.parametrize(
    "target, language", [("directx", "hlsl"), ("wgsl", "wgsl"), ("slang", "slang")]
)
def test_kernel_arguments_may_have_aliased_types(tmp_path, target, language):
    path = tmp_path / "run.cu"
    path.write_text(ALIASED_ARGUMENTS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    checked = validators.validate(language, code, "compute")
    assert checked.accepted, checked.log


@pytest.mark.parametrize(
    "target, language", [("directx", "hlsl"), ("wgsl", "wgsl"), ("slang", "slang")]
)
def test_methods_of_texels_know_their_type(tmp_path, target, language):
    path = tmp_path / "run.rs"
    path.write_text(TEXEL_METHODS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "truncate" not in code
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    checked = validators.validate(language, code, "fragment")
    assert checked.accepted, checked.log
