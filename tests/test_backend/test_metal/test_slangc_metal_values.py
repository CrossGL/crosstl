"""Metal in the forms that slangc writes: one structure for all resources, casts for the types of literals and pointers.

slangc gives each function a ``thread KernelContext*`` with the buffers, textures and workgroup variables of the
program, hands arrays on as ``array<T, int(N)> thread*``, and puts address spaces and ``const`` after a type.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
INPUT = [float(k + 5) for k in range(16)]

# The functions read, write and pass on the resources of the structure.
CONTEXT = """
struct Weights { float scale; float3 bias; };
struct Context { float device* in; float device* out; Weights constant* weights; int threadgroup* cell; uint lane; };
float loaded(Context thread* context, int i) { return *(context->in + i) * context->weights->scale; }
void stored(Context thread* context, int i, float value) { *(context->out + i) = value + context->weights->bias.y; }
void twice(int i, Context thread* context) { stored(context, i, loaded(context, i) * 2.0f); }
[[kernel]] void run(uint3 id [[thread_position_in_grid]], float device* in_1 [[buffer(0)]],
                    float device* out_1 [[buffer(1)]], Weights constant* weights_1 [[buffer(2)]]) {
  thread Context context;
  (&context)->in = in_1; (&context)->out = out_1; (&context)->weights = weights_1;
  threadgroup int cell_1; (&context)->cell = &cell_1;
  (&context)->lane = id.x;
  cell_1 = int(*(in_1 + 3));
  int a = atomic_exchange_explicit(((atomic_int threadgroup*)(&cell_1)), int(20), memory_order_relaxed);
  int b = atomic_fetch_min_explicit(((atomic_int threadgroup*)((&context)->cell)), int(-3), memory_order_relaxed);
  int expected = int(-3);
  bool same = atomic_compare_exchange_weak_explicit(((atomic_int threadgroup*)(&cell_1)), &expected, int(6),
                                                    memory_order_relaxed, memory_order_relaxed);
  twice(0, &context); twice(1, &context);
  stored(&context, 2, float(a * int(100) + b)); stored(&context, 3, float(*(&context)->cell + int(same)));
  *((&context)->out + 4) = float((&context)->lane);
}
"""
CONTEXT_VALUES = [31, 37, 821, 8, 0]

ARRAYS = """
typedef array<float, 3> Triple;
using Pair = array<Triple, int(2)>;
struct Row { Triple values; float at(int i) const { return values[i]; } };
float total(array<float, int(3)> const thread* v) {
  thread array<float, int(3)> own = *v; own[int(0)] = 0.0f; return own[0] + own[1] + own[2];
}
void scale(array<float, int(3)> thread* v, float by) { (*v)[int(1)] = (*v)[int(1)] * by; }
void both(Triple thread* v) { scale(v, 3.0f); scale(v, 2.0f); }
void assign(thread Triple& to, Triple from) { to = from; to[2] += 1.0f; }
float corner(thread const Pair& p) { return p[1][2]; }
[[kernel]] void run(float device* in [[buffer(0)]], float device* out [[buffer(1)]]) {
  thread array<float, int(3)> a; a[0] = in[0]; a[1] = in[1]; a[2] = in[2];
  out[0] = total(&a) + a[0]; scale(&a, 2.0f); out[1] = a[1]; both(&a); out[2] = a[1];
  Triple b; assign(b, a); out[3] = b[0]; out[4] = b[2]; out[5] = a[2];
  Pair p = {a, b}; out[6] = corner(p);
  Row r; r.values = Triple{1.0f, 2.0f, 3.0f}; out[7] = r.at(1); const Triple c = r.values; out[8] = c[2];
}
"""
ARRAYS_VALUES = [18, 12, 72, 5, 8, 7, 8, 2, 3]

# The size and the type of an array, and the sizes of a matrix, come from the argument.
DEDUCED = """
template <typename T, size_t N> T sum(thread const T (&v)[N]) { T t = 0; for (uint k = 0; k < N; k++) t += v[k]; return t; }
template <uint N> void twice(thread float (&v)[N]) { for (uint k = 0; k < N; k++) v[k] *= 2; }
template <typename T, uint R, uint C> T last(thread const T (&m)[R][C]) { return m[R - 1][C - 1]; }
template <typename T, int A, int B> matrix<T,A,B> product(matrix<T,A,B> m1, matrix<T,A,B> m2) {
  matrix<T,A,B> result; for (int i = 0; i < A; i++) result[i] = m1[i] * m2[i]; return result;
}
[[kernel]] void run(float device* in [[buffer(0)]], float device* out [[buffer(1)]]) {
  float a[4] = {in[0], in[1], in[2], in[3]}; int n[3] = {1, 2, 30};
  float b[2][3] = {{in[0], in[1], in[2]}, {in[3], in[4], in[5]}};
  out[0] = sum(a); out[1] = sum(n); twice(a); out[2] = a[3]; out[3] = last(b);
  matrix<float,int(2),int(2)> m = matrix<float,int(2),int(2)>(in[0], in[1], in[2], in[3]);
  matrix<float,int(2),int(2)> p = product(m, float2x2(2.0f)); out[4] = p[0][0]; out[5] = p[1][0] + p[1][1];
  matrix<float,2,3> w = product(float2x3(3.0f), float2x3(float3(in[0]), float3(in[1]))); out[6] = w[0][0] + w[1][1];
}
"""
DEDUCED_VALUES = [26, 33, 16, 10, 10, 16, 33]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, expected",
    [
        pytest.param(CONTEXT, CONTEXT_VALUES, id="context"),
        pytest.param(ARRAYS, ARRAYS_VALUES, id="arrays"),
        pytest.param(DEDUCED, DEDUCED_VALUES, id="deduced"),
    ],
)
def test_values(tmp_path, source, expected, target):
    buffers = [("f", INPUT), ("f", [0.0] * len(expected))]
    if source is CONTEXT:
        buffers.append(("f", [3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    out = kernel_values(tmp_path, _HEADER + source, target, buffers, 1)[1]
    assert out == pytest.approx(expected)


def _translated(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(_HEADER + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "wgsl"])
def test_the_functions_take_the_buffers_and_not_the_structure(tmp_path, target):
    code = _translated(tmp_path, CONTEXT, target)
    # The number of the thread is the only member left.
    members = re.search(r"struct Context\s*\{([^}]*)\}", code)[1]
    assert re.findall(r"\b(in\w*|out\w*|weights|cell|lane)\b", members) == ["lane"]


TEXTURE = """
struct Context { texture2d<float, access::sample> image; sampler smooth; float device* out; };
float2 sampled(float2 at, Context thread* context) {
  return ((context->image).sample((context->smooth), at, level(0.0f))).xy;
}
[[kernel]] void run(uint3 id [[thread_position_in_grid]], texture2d<float, access::sample> image_1 [[texture(0)]],
                    sampler smooth_1 [[sampler(0)]], float device* out_1 [[buffer(0)]]) {
  thread Context context;
  (&context)->image = image_1; (&context)->smooth = smooth_1; (&context)->out = out_1;
  *((&context)->out + id.x) = sampled(float2(0.5f), &context).x;
}
"""


@pytest.mark.parametrize(
    "target, words",
    [
        ("directx", r"\w*image\w*\.SampleLevel\(\w*smooth\w*, at, "),
        ("opengl", r"textureLod\(\w+, at, "),
        ("slang", r"\w*image\w*\.SampleLevel\(\w*smooth\w*, at, "),
        ("wgsl", r"textureSampleLevel\(\w*image\w*, \w*smooth\w*, at, "),
        ("vulkan", r"OpImageSampleExplicitLod"),
    ],
)
def test_a_texture_of_the_structure_is_sampled(tmp_path, target, words):
    assert re.search(words, _translated(tmp_path, TEXTURE, target))


BARRIER = """
[[kernel]] void run(uint3 id [[thread_position_in_grid]], float device* out [[buffer(0)]]) {
  threadgroup float shared[2];
  shared[id.x & 1] = 1.0f;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture
                      | mem_flags::mem_threadgroup_imageblock);
  out[id.x] = shared[0];
}
"""


@pytest.mark.parametrize(
    "target, words",
    [
        ("directx", "AllMemoryBarrierWithGroupSync();"),
        ("wgsl", "workgroupBarrier();"),
        ("vulkan", "OpControlBarrier"),
    ],
)
def test_a_barrier_over_all_memory(tmp_path, target, words):
    assert words in _translated(tmp_path, BARRIER, target)


def test_a_barrier_over_an_imageblock_is_refused(tmp_path):
    source = """
struct Pixel { half4 colour [[color(0)]]; };
kernel void run(imageblock<Pixel> block, ushort2 at [[thread_position_in_threadgroup]]) {
  Pixel p = block.read(at); p.colour.x = 1.0h; block.write(p, at);
  threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
}
"""
    with pytest.raises(Exception, match="mem_threadgroup_imageblock"):
        _translated(tmp_path, source, "crossgl")
