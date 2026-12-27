"""Forms that stopped a path tracer and a lighting program from being translated."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

OWN_OPERATORS = """
inline __device__ float3 operator*(const float3& a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__global__ void run(float3* p, float u, float v) {
    float3 n = p[0];
    p[1] = n * FUNCTION;
}
"""

TRAIT_SELF = """
use spirv_std::spirv;
trait Curve { fn eval(&self, v: f32) -> f32; }
struct Falloff { bias: f32 }
impl Falloff { fn twice(a: f32) -> f32 { a * 2.0 } }
impl Curve for Falloff {
    fn eval(&self, v: f32) -> f32 { v * Self::twice(v) + self.bias }
}
fn shade<C: Curve>(curve: &C, v: f32) -> f32 { curve.eval(v) }
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32]) {
    out[0] = shade(&Falloff { bias: 1.0 }, out[1]);
}
"""

SEVERAL_PIPELINES = """
use spirv_std::{spirv, glam::{UVec2, UVec3, Vec3, Vec4}, Image};
#[repr(C)] #[derive(Clone, Copy)] pub struct Light { pos: Vec3, power: f32 }
fn sum(lights: &[Light], count: usize) -> f32 {
    let mut total = 0.0;
    for i in 0..count { total += lights[i].power; }
    total
}
#[spirv(fragment)]
pub fn fs_main(
    #[spirv(uniform, descriptor_set = 0, binding = 0)] tint: &Vec4,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lights: &[Light],
    out: &mut Vec4,
) { *out = *tint * sum(lights, 4); }
#[spirv(compute(threads(8, 8)))]
pub fn filter(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0)] src: &Image!(2D, format=rgba16f, sampled=false),
    #[spirv(descriptor_set = 0, binding = 1)] dst: &Image!(2D, format=rgba16f, sampled=false),
) {
    let size: UVec2 = src.query_size();
    if id.x >= size.x { return; }
    let c: Vec4 = src.read(UVec2::new(id.x, id.y));
    unsafe { dst.write(UVec2::new(id.x, id.y), c * 0.5); }
}
"""


@pytest.mark.parametrize(
    "function",
    ["fmaxf(0.0f, 1.0f - u)", "sqrtf(fminf(u, v))", "hypotf(u, v)", "cbrtf(u)"],
)
def test_library_functions_type_the_operand_of_an_operator(tmp_path, function):
    """The CUDA output kept ``*`` between a ``float3`` and a call whose type it did not know."""
    path = tmp_path / "run.cu"
    path.write_text(OWN_OPERATORS.replace("FUNCTION", function))
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert "(n * " not in code
    if validators.available("cuda"):
        verdict = validators.validate("cuda", code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_self_in_a_trait_names_the_functions_of_the_type(tmp_path, target):
    (out,) = kernel_values(
        tmp_path, TRAIT_SELF, target, [("f", [0.0, 3.0])], 1, suffix=".rs"
    )
    assert out[0] == 19.0


@pytest.mark.parametrize("target", ["wgsl", "rust", "slang", "directx"])
def test_pipelines_of_one_file_number_their_resources_alone(tmp_path, target):
    path = tmp_path / "run.rs"
    path.write_text(SEVERAL_PIPELINES)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target != "directx" and validators.available(target):
        for stage in ("fragment", "compute"):
            verdict = validators.validate(target, code, stage)
            assert verdict.accepted, verdict.log
