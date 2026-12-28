"""``max_total_threads_per_threadgroup`` of kernels, and structures with an alignment declared in a function."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
PARAMETERS = (
    "(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 1; }"
)
LIMIT = re.compile(
    r"\[\[max_total_threads_per_threadgroup\(([^\]]*)\)\]\] kernel void (\w+)\("
)

DECLARATIONS = """
namespace sizes { constant constexpr int kThreads = 64; enum Side { WIDE = 32 }; }
enum class Mode : uint { SMALL = 16 };
constant constexpr uint texture = 8;
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "program.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "head",
    [
        "[[max_total_threads_per_threadgroup({})]] kernel void k",
        "[[kernel, max_total_threads_per_threadgroup({})]] void k",
        "[[max_total_threads_per_threadgroup({})]] [[kernel]] void k",
        "kernel void k [[max_total_threads_per_threadgroup({})]] ",
    ],
)
def test_a_kernel_keeps_its_thread_limit(tmp_path, head):
    out = _translate(tmp_path, head.format(64) + PARAMETERS)
    assert LIMIT.findall(out) == [("64", "k")]


@pytest.mark.parametrize(
    ("limit", "value"),
    [
        ("sizes::kThreads * 2", "128"),
        ("sizes::WIDE", "32"),
        ("uint(Mode::SMALL)", "16"),
        ("texture", "8"),
    ],
)
def test_a_thread_limit_is_a_number(tmp_path, limit, value):
    kernel = f"[[kernel, max_total_threads_per_threadgroup({limit})]] void k"
    out = _translate(tmp_path, DECLARATIONS + kernel + PARAMETERS)
    assert LIMIT.findall(out) == [(value, "k")]


def test_each_instance_of_a_kernel_template_has_its_own_limit(tmp_path):
    source = """
template <typename T, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void gemm(
    device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = WM; }
template [[host_name("wide")]] [[kernel]] void gemm<float, 2, 4>(device float* o, uint i);
template [[host_name("narrow")]] [[kernel]] void gemm<half, 1, 2>(device half* o, uint i);
"""
    assert {
        name: value for value, name in LIMIT.findall(_translate(tmp_path, source))
    } == {"wide": "256", "narrow": "64"}


def test_a_thread_limit_calls_a_constexpr_helper_with_named_constants(tmp_path):
    source = """
namespace tile {
    constant constexpr int span = 40;
}
constant constexpr int lanes = 16;
constant constexpr int groups = 2;
inline constexpr int choose(int x, int y) {
    return x > y ? 6 : x == y ? 4 : groups;
}
template <int W>
[[max_total_threads_per_threadgroup(choose(W, tile::span) * lanes)]]
kernel void scale(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = W; }
template [[host_name("low")]] kernel void scale<8>(device float* o, uint i);
template [[host_name("middle")]] kernel void scale<40>(device float* o, uint i);
template [[host_name("high")]] kernel void scale<80>(device float* o, uint i);
"""
    assert {
        name: value for value, name in LIMIT.findall(_translate(tmp_path, source))
    } == {"low": "32", "middle": "64", "high": "96"}


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan", "wgsl"])
def test_other_targets_have_no_thread_limit(tmp_path, backend):
    kernel = "[[kernel, max_total_threads_per_threadgroup(64)]] void k"
    out = _translate(tmp_path, kernel + PARAMETERS, backend)
    assert "max_total_threads" not in out


def test_a_crossgl_kernel_may_declare_a_limit_with_a_constant(tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text("""
shader S {
    const int THREADS = 64;
    compute {
        layout(local_size_x = 8) in;
        void main() @max_total_threads_per_threadgroup(THREADS * 2) { }
    }
}
""")
    out = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "[[max_total_threads_per_threadgroup(THREADS * 2)]] kernel void" in out


ALIGNED = """
kernel void k(device float* o [[buffer(0)]], device uint* s [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  constexpr int WIDTH = 32;
  struct alignas(16) Quad { float b; };
  struct alignas(float4) Named { float3 b; char c; };
  struct alignas(WIDTH) Wide { float b; };
  Quad q; q.b = o[i];
  Named n; n.b = float3(1);
  Wide w; w.b = 2;
  o[i] = q.b + n.b.x + w.b;
  s[0] = sizeof(Quad); s[1] = sizeof(Named); s[2] = sizeof(Wide); s[3] = alignof(Wide);
}
"""


def _sizes(out):
    return [int(value) for value in re.findall(r"s\[\d\] = (\d+)u?;", out)]


def test_a_structure_declared_in_a_function_keeps_its_alignment(tmp_path):
    out = _translate(tmp_path, ALIGNED)
    alignments = re.findall(r"struct alignas\((\d+)\) \w*?_(Quad|Named|Wide)\b", out)
    assert alignments == [("16", "Quad"), ("16", "Named"), ("32", "Wide")]
    assert _sizes(out) == [16, 32, 32, 32]


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_its_size_is_metals_on_other_targets(tmp_path, backend):
    assert _sizes(_translate(tmp_path, ALIGNED, backend)) == [16, 32, 32, 32]


def test_a_union_declared_in_a_function_keeps_its_alignment(tmp_path):
    out = _translate(
        tmp_path,
        """
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  union alignas(16) Bits { float f; uint u; };
  Bits bits; bits.f = float(i);
  o[i] = bits.u + sizeof(Bits);
}
""",
    )
    assert re.search(r"union alignas\(16\) \w*Bits \{", out)
    assert "+ 16;" in out
