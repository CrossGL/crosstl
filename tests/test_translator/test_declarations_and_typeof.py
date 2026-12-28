"""Variables declared with their structure, ``typeof`` and statement expressions in CUDA, HIP and OpenCL C sources."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

RECORDS = """
struct Q { float a; int b; } q0;
__constant__ struct { int n; } R = {3};
static __device__ const struct T { float a[2]; int b; } tab[2] = { {{1.f, 2.f}, 3}, {{4.f, 5.f}, 6} };
__global__ void k(float* o) {
    struct { float a; int b; } v = {1.f, 2};
    const struct L { int z; } l = {4};
    o[0] = v.a + v.b + l.z + tab[1].a[0] + R.n;
}
"""

SWAPS = """
#define SWAP(a, b) do { __typeof__(a) t_ = a; a = b; b = t_; } while (0)
#define MAX(a, b) ({ typeof(a) _a = (a); __typeof__(b) _b = (b); _a > _b ? _a : _b; })
struct R { float w; int id; };
__global__ void k(uint2* kv, R* r, float* o) {
    uint2 a = kv[0], b = kv[1];
    if (a.x > b.x) SWAP(a, b);
    kv[0] = a; kv[1] = b;
    SWAP(r[0], r[1]);
    SWAP(r[0].w, o[1]);
    typeof(o[0]) z = 3;
    __typeof__(*r) q = r[1];
    __typeof__(r[0].id) h = 7;
    typeof(a.x + 1u) s = -1;
    o[0] = MAX(o[2], z) + q.w + h + (s >> 31);
}
"""


def _dialect(source, suffix):
    if suffix != ".cl":
        return source
    source = source.replace("static __device__ const", "constant")
    source = source.replace("struct Q { float a; int b; } q0;", "")
    source = source.replace("struct R {", "typedef struct {").replace(
        "int id; };", "int id; } R;"
    )
    head, body = source.split("__global__ void k(")
    parameters, body = body.split(")", 1)
    parameters = ", ".join(f"global {item.strip()}" for item in parameters.split(","))
    return f"{head}kernel void k({parameters}){body}".replace(
        "__constant__", "constant"
    )


@pytest.mark.parametrize("target", ["rust", "directx", "opengl", "vulkan", "wgsl"])
@pytest.mark.parametrize("suffix", [".cu", ".hip", ".cl"])
def test_swap_and_max_macros_keep_the_types_of_their_arguments(
    tmp_path, suffix, target
):
    pairs, records, values = kernel_values(
        tmp_path,
        _dialect(SWAPS, suffix),
        target,
        [
            ("I", [9, 1, 4, 2]),
            ("I", [0x3F800000, 1, 0x40000000, 2]),
            ("f", [0.0, 8.0, 5.0, 0.0]),
        ],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(pairs) == [4, 2, 9, 1]
    assert list(records) == [0x41000000, 2, 0x3F800000, 1]
    assert list(values) == [5.0 + 1.0 + 7.0 + 1.0, 2.0, 5.0, 0.0]


@pytest.mark.parametrize("target", ["slang", "metal", "opencl", "rust", "wgsl"])
@pytest.mark.parametrize("suffix", [".cu", ".hip", ".cl"])
def test_a_structure_that_declares_variables_is_declared_first(
    tmp_path, suffix, target
):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(_dialect(RECORDS, suffix))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "R_type" in code
    if validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


def test_a_statement_expression_that_returns_is_refused(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(
        "__global__ void k(int* o) { o[0] = ({ int a = o[1]; if (a) return; a; }); }"
    )
    with pytest.raises(SyntaxError):
        crosstl.translate(str(path), backend="metal")


def test_attributes_behind_a_structure_are_no_variables(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(
        "struct A { int x; } __attribute__((aligned(4)));\n"
        "__constant__ struct B { int y; } __attribute__((aligned(4))) limits;\n"
        "__global__ void k(int* o, const A* a) { o[0] = a[1].x + limits.y; }"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "__attribute__" not in code
    assert "var<uniform> limits: B;" in code


@pytest.mark.parametrize("target", ["vulkan", "directx", "rust"])
def test_a_texture_takes_no_binding_of_a_global_constant(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(
        "__constant__ struct Params { int nx, ny; } P;\n"
        "__global__ void filter(cudaTextureObject_t tex, float* o, int w) {\n"
        "    o[0] = tex2D<float4>(tex, .5f, .5f).x * w * P.nx; }"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "vulkan":
        slots = [line for line in code.splitlines() if " Binding " in line]
        assert len(slots) == len({line.rsplit(" ", 1)[1] for line in slots}) == 4


@pytest.mark.parametrize("target", ["wgsl", "rust"])
@pytest.mark.parametrize(
    "source",
    [
        "__global__ void k(cudaTextureObject_t t, float* o, int w) { o[0] = tex2D<float4>(t, .5f, .5f).x * w; }",
        "__global__ void k(int* o, unsigned m) { int b = o[1]; o[0] = b + __brev(m); }",
        "__global__ void k(int* o) { short h = 70000; unsigned char c = 300; o[0] = h + c + (short)70000; }",
        "enum Op { ADD, MUL };\n__global__ void k(int* o, int op) { switch ((Op)op) { case ADD: o[0] = 1; break;"
        " case MUL: o[0] = 2; break; default: o[0] = 3; } }",
    ],
    ids=["texture", "reversed-bits", "wrapped-literal", "enum-switch"],
)
def test_mixed_operands_get_their_conversions(tmp_path, source, target):
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not validators.available(target):
        pytest.skip(f"needs the {target} compiler")
    result = validators.validate(target, code, "compute")
    assert result.accepted, result.log


TUPLE_CONSTRUCTOR = """
use spirv_std::{spirv, glam::{UVec3, Vec2, Vec4}};
pub struct Rng(u32);
impl Rng {
    pub fn new(seed: u32) -> Self { Self(seed.wrapping_mul(3)) }
    pub fn next(&mut self) -> u32 { self.0 ^= self.0 << 1; self.0 }
}
#[derive(Copy, Clone)] #[repr(C)] pub struct Camera { eye: Vec4 }
#[spirv(vertex)]
pub fn main_vs(#[spirv(vertex_index)] vi: i32, #[spirv(uniform, descriptor_set = 0, binding = 0)] cam: &Camera,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] parts: &[Vec4], #[spirv(position)] pos: &mut Vec4) {
    *pos = cam.eye + parts[vi as usize];
}
#[spirv(compute(threads(1)))]
pub fn update(#[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] parts: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] seeds: &mut [u32]) {
    let mut rng = Rng::new(seeds[id.x as usize]);
    seeds[id.x as usize] = rng.next();
    parts[id.x as usize] *= 2.0;
}
"""


@pytest.mark.parametrize("target", ["metal", "directx", "vulkan", "wgsl", "rust"])
def test_a_uniform_and_a_buffer_of_two_pipelines_share_a_number(tmp_path, target):
    path = tmp_path / "shader.rs"
    path.write_text(TUPLE_CONSTRUCTOR)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "metal":
        kernel = code[code.index("kernel void") :].split("{")[0]
        assert "parts [[buffer(0)]]" in kernel and "cam" not in kernel
    if target in ("wgsl", "rust") and validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


@pytest.mark.parametrize("target", ["rust", "opengl", "vulkan"])
def test_a_self_constructor_makes_the_tuple_structure(tmp_path, target):
    source = TUPLE_CONSTRUCTOR.replace("#[spirv(vertex)]", "").replace(
        "#[spirv(vertex_index)] vi: i32", "vi: i32"
    )
    start, end = source.index("pub fn main_vs"), source.index("#[spirv(compute")
    _parts, seeds = kernel_values(
        tmp_path,
        source[:start] + source[end:],
        target,
        [("f", [1.0] * 4), ("I", [5, 0])],
        1,
        suffix=".rs",
    )
    assert seeds[0] == 15 ^ 30


@pytest.mark.parametrize("target", ["rust", "directx", "wgsl"])
def test_an_auto_pointer_takes_the_type_of_its_cast(tmp_path, target):
    source = """
    using dim = struct { int rows, cols; };
    __global__ void k(const float* in, int* o, dim d) {
        auto lanes = reinterpret_cast<const uint32_t*>(in);
        o[0] = (lanes[0] & 0x80000000u) ? d.cols : d.rows;
        o[1] = lanes[1] >> 23;
    }
    """
    _in, out = kernel_values(
        tmp_path,
        source.replace(", dim d", "").replace(
            "{\n        auto", "{ dim d{3, 4};\n        auto"
        ),
        target,
        [("f", [-1.0, 2.0]), ("i", [0, 0])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(out) == [4, 128]
