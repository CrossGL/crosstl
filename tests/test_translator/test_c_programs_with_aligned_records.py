"""CUDA and HIP kernels whose structures have a declared alignment, and entry points that share what they bind."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

RECORDS = """
struct Sphere { float3 center; float radius; int id; alignas(16) float3 color; };
struct __align__(16) Node { float low[2]; float w; };
struct Outer { float a; Node node; float b; };
__global__ void k(const Sphere* s, const Outer* n, Node one, float* o) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2) o[i] = s[i].color.z + 10.0f * n[i].node.w + 100.0f * n[i].b + 1000.0f * one.w;
}
"""
NODES = """
struct alignas(16) Node { float low[2]; float w; int count; float cost; };
__global__ void k(const Node* n, Node* o) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2) { Node made = {{n[i].cost, n[i].low[1]}, n[i].w, i}; o[i] = made; }
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_gap_at_the_end_of_an_aligned_structure_is_kept(tmp_path, target, suffix):
    nodes = [float(value) for value in range(1, 17)]
    result = kernel_values(
        tmp_path, NODES, target, [("f", nodes), ("f", [9.0] * 16)], 2, suffix
    )
    written = result[1]
    assert written[0:3] == [5.0, 2.0, 3.0]
    assert written[8:11] == [13.0, 10.0, 11.0]
    assert written[4] == written[12] == 0.0


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize(
    "target", ("metal", "opengl", "vulkan", "directx", "wgsl", "slang", "rust", "mojo")
)
def test_gaps_between_members_are_declared(tmp_path, target, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(RECORDS)
    assert crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_a_list_of_values_does_not_meet_a_gap_between_members(tmp_path, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(
        RECORDS.replace("if (i < 2)", "Outer x = {1.0f, one, 2.0f}; if (x.b > 0)")
    )
    with pytest.raises(Exception, match="declared alignment"):
        crosstl.translate(str(path), backend="metal")


TWO_KERNELS = """
struct Table { uint32_t* keys; uint32_t mask;
  __device__ uint32_t find(uint32_t k) const { return keys[k & mask]; } };
__global__ void build(const uint32_t* in, uint32_t* keys, uint32_t mask) {
  Table t{keys, mask}; keys[threadIdx.x] = t.find(in[threadIdx.x]);
}
__global__ void query(const uint32_t* in, uint32_t* keys, uint32_t mask, int* out) {
  Table t{keys, mask}; out[threadIdx.x] = t.find(in[threadIdx.x]);
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_kernels_with_pointers_in_structures_share_a_spirv_module(tmp_path, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(TWO_KERNELS)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert code.count("OpEntryPoint GLCompute") == 2


COUNTED = """
use spirv_std::arch::atomic_i_add;
use spirv_std::{spirv, memory::{Scope, Semantics}};
#[derive(Clone, Copy)] #[repr(C)] pub struct Pair { pub a: f32, pub b: f32 }
#[spirv(compute(threads(1)))]
pub fn count(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pairs: &mut [Pair],
    #[spirv(workgroup)] tally: &mut u32,
) {
    *tally = 4;
    unsafe { atomic_i_add::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(tally, 3); }
    pairs[0] = Pair { a: *tally as f32, b: pairs[0].a };
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_an_atomic_is_read_in_a_named_member(tmp_path, target):
    buffers = [("f", [5.0, 6.0])]
    assert kernel_values(tmp_path, COUNTED, target, buffers, 1, ".rs") == [[7.0, 5.0]]


def test_a_hip_kernel_may_have_the_name_of_a_shading_function(tmp_path):
    path = tmp_path / "k.rs"
    path.write_text(
        COUNTED.replace("threads(1)", "threads(64)").replace("fn count", "fn step")
    )
    assert " step(" in crosstl.translate(str(path), backend="hip")


def test_a_list_that_a_function_follows_may_be_read_only_in_opencl(tmp_path):
    path = tmp_path / "k.rs"
    path.write_text("""
use spirv_std::glam::UVec3;
use spirv_std::spirv;
fn last(next: &[u32], i: usize) -> u32 {
    let mut j = next[i];
    while next[j as usize] != u32::MAX { j = next[j as usize]; }
    j
}
#[spirv(compute(threads(64)))]
pub fn k(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ends: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] next: &[u32],
) {
    ends[id.x as usize] = last(next, id.x as usize);
}
""")
    code = crosstl.translate(str(path), backend="opencl")
    assert "__global const uint" in code


def test_opencl_compares_a_pointer_with_an_array(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text("""
__global__ void k(const int* in, int* out) {
  int stack[8]; int* top = stack; *top++ = in[0]; int sum = 0;
  while (top != stack) { int v = *--top; sum += v; if (v > 1 && top - stack < 7) { *top++ = v / 2; *top++ = v / 3; } }
  out[0] = sum;
}
""")
    assert "!= stack" in crosstl.translate(str(path), backend="opencl")


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_aligned_structures_of_opencl_keep_their_gaps(tmp_path, target):
    source = """
typedef struct { float4 a; } __attribute__((aligned(64))) S;
typedef struct { float a; float b __attribute__((aligned(16))); } T;
kernel void k(global const S* s, global T* t, global float* o) {
  size_t i = get_global_id(0); o[i] = s[i].a.y + t[i].b; t[i].b = 9;
}
"""
    wide, spaced = [0.0] * 32, [0.0] * 16
    wide[1], wide[17], spaced[4], spaced[12] = 5.0, 6.0, 1.0, 2.0
    buffers = [("f", wide), ("f", spaced), ("f", [0.0] * 2)]
    result = kernel_values(tmp_path, source, target, buffers, 2, ".cl")
    assert result[2] == [6.0, 8.0]
    assert [i for i, value in enumerate(result[1]) if value == 9.0] == [4, 12]
