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
