"""Functions of the source that share a name with the Metal library's functions.

Under ``using namespace metal;`` a call finds the functions of both ([namespace.udir]/2) and takes the best match, so
the source's ``max(bool, bool)`` must not take ``max(x, 3.0f)`` over from the library.
"""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def translate(tmp_path, source, backend):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def called(output, target):
    return re.search(
        rf"(?<![\w.]){re.escape(target)} = (?:int\()?(\w+)\(", output
    ).group(1)


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_the_library_keeps_the_calls_it_matches_better(tmp_path, backend):
    output = translate(
        tmp_path,
        """
struct Pair { float a; float b; };
inline bool max(bool a, bool b) { return max(static_cast<uint32_t>(a), static_cast<uint32_t>(b)); }
inline Pair max(Pair a, Pair b) { Pair r; r.a = max(a.a, b.a); r.b = metal::max(a.b, b.b); return r; }
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float x = max(o[i], 3.0f);
  Pair p = {x, 2.0f};
  Pair q = max(p, p);
  bool b = max(x > 2.0f, i > 2);
  o[i] = b ? q.a : q.b;
}
""",
        backend,
    )
    assert called(output, "x") == "max"
    assert called(output, "r.a") == called(output, "r.b") == "max"
    pair, boolean = called(output, "q"), called(output, "b")
    assert len({pair, boolean, "max"}) == 3
    assert re.search(rf"Pair {pair}\(Pair a, Pair b\)", output)
    assert re.search(rf"bool {boolean}\(bool a, bool b\)", output)


def test_promotion_to_the_source_function_beats_a_library_conversion(tmp_path):
    output = translate(
        tmp_path,
        """
inline int pow(int a, int b) { int r = 1; for (int i = 0; i < b; i++) r *= a; return r; }
inline half mix(half a) { return a; }
float saturate(float x) { return x + 1.0f; }
kernel void k(device int* o [[buffer(0)]], device short* s [[buffer(1)]], device half* h [[buffer(2)]]) {
  o[0] = pow(o[1], 3);
  o[1] = pow(s[1], 3);
  o[2] = int(pow(float(o[1]), 3.0f));
  h[1] = saturate(h[2]);
  h[2] = mix(h[1], h[2], 0.5h);
  h[3] = mix(h[1]);
  h[4] = half(1.0h) * half(saturate(2.0f));
}
""",
        "metal",
    )
    source_pow = re.search(r"int (\w+)\(int a, int b\)", output).group(1)
    assert called(output, "o[0]") == called(output, "o[1]") == source_pow != "pow"
    assert called(output, "o[2]") == "pow"
    assert called(output, "h[1]") == "saturate"
    assert called(output, "h[2]") == "mix"
    assert called(output, "h[3]") == re.search(r"half (\w+)\(half a\)", output).group(1)
    assert re.search(r"half\(saturate_\w+\(2\.0\)\)", output)


def test_a_function_in_a_namespace_hides_the_library(tmp_path):
    output = translate(
        tmp_path,
        """
namespace lib {
inline float max(float a, float b) { return a - b; }
inline float larger(half a, half b) { return max(a, b); }
}
kernel void k(device float* o [[buffer(0)]]) { o[0] = lib::larger(half(o[1]), half(o[2])); o[1] = max(o[1], o[2]); }
""",
        "metal",
    )
    source_max = re.search(r"float (\w+)\([^()]*\) \{\s*return a - b;", output).group(1)
    assert f"return {source_max}(" in output
    assert called(output, "o[1]") == "max" != source_max


def test_a_qualified_name_is_looked_up_from_the_enclosing_namespaces(tmp_path):
    output = translate(
        tmp_path,
        """
namespace lib {
namespace detail {
inline float scale(float a) { return a * 2.0f; }
inline float scale(float2 a) { return a.x * 3.0f; }
}
inline float both(float a) { return detail::scale(a) + detail::scale(float2(a)); }
}
inline float scale(float a) { return a * 5.0f; }
kernel void k(device float* o [[buffer(0)]]) { o[0] = lib::both(o[1]) + scale(o[2]); }
""",
        "metal",
    )
    names = {
        factor: (
            re.search(
                rf"float (\w+)\([^()]*\) \{{\s*return [\w.]+ \* {factor}", output
            ).group(1)
        )
        for factor in "235"
    }
    assert len(set(names.values())) == 3
    assert f"return {names['2']}(a) + {names['3']}(float2(a))" in output
    assert f" + {names['5']}(o[2])" in output


def test_a_constant_of_the_file_sizes_a_threadgroup_array(tmp_path):
    # `D` is spelled like a template parameter left without an argument.
    source = """
constant uint D = 16;
template <typename T>
inline T inner(device const T* a, threadgroup T rows[D][D], uint2 t) { rows[t.y][t.x] = a[t.x]; return rows[0][t.x]; }
template <typename T>
kernel void k(device const T* a [[buffer(0)]], device T* o [[buffer(1)]], uint2 t [[thread_position_in_threadgroup]]) {
  threadgroup T rows[D][D];
  o[t.x] = inner(a, rows, t);
}
template [[host_name("a")]] kernel void k<float>(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
                                                 uint2 t [[thread_position_in_threadgroup]]);
"""
    for backend in ("directx", "opengl"):
        output = translate(tmp_path, source, backend)
        assert re.search(r"groupshared float|shared float", output)
        assert "inner_float" in output


SCALAR_DOT = """
inline float dot(float a, float b) { return a - b; }
kernel void probe(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    float x = values[i];
    float vector_result = dot(float4(x, 2.0f, 3.0f, 4.0f), float4(2.0f, 3.0f, 4.0f, 5.0f));
    float scalar_result = dot(x, 2.0f);
    values[i + 1] = vector_result;
    values[i + 2] = scalar_result;
}
"""


def test_no_library_ranking_when_only_the_scalar_overload_is_declared(
    monkeypatch, tmp_path
):
    from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter

    rank = MetalToCrossGLConverter.metal_source_overload_argument_match_rank
    ranked = set()

    def record(self, argument, actual_type, parameter):
        if actual_type == "float4":
            ranked.add(parameter.name)
        return rank(self, argument, actual_type, parameter)

    monkeypatch.setattr(
        MetalToCrossGLConverter, "metal_source_overload_argument_match_rank", record
    )
    output = translate(tmp_path, SCALAR_DOT, "opengl")
    assert called(output, "vector_result") == "dot"
    assert called(output, "scalar_result") != "dot"
    assert ranked and ranked <= {"a", "b"}


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
def test_scalar_and_vector_dot_execute(tmp_path, target):
    from tests.kernel_value_helpers import kernel_values

    source = HEADER + SCALAR_DOT.replace("probe(", "run_dot(")
    words = [4.0, -7.0, -7.0, 99.0]
    result = kernel_values(tmp_path, source, target, [("f", words)], 1)
    assert result == [[4.0, 46.0, 2.0, 99.0]]
