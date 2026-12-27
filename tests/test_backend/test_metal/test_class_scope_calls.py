"""Function templates called from constructors, member initializers and data members (issue 2685)."""

import re
import shutil
import subprocess

import pytest

import crosstl

TARGETS = ("metal", "directx", "opengl")

HALVES = """
template <typename T, enable_if_t<is_integral_v<T>, bool> = true> T half_of(T a) { return a / T(2); }
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true> T half_of(T a) { return a * T(0.5); }
"""

LOADER = """
template <int width = 8>
inline constexpr short bytes_per_word() { return width / 8; }

template <typename T, int factor>
struct Loader {
  static constant constexpr const short word_bytes = bytes_per_word();
  const int stride;
  const int pitch;
  Loader(int ld) thread
      : stride(ld * word_bytes / factor), pitch(ld * bytes_per_word<16>()) {}
};

kernel void probe(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  int ld = int(tid);
  Loader<float, 2> loader(ld);
  out[tid] = float(loader.stride + loader.pitch);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _assert_calls_are_defined(output, prefix):
    called = set(re.findall(rf"\b({prefix}\w*)\(", output))
    defined = set(re.findall(rf"\w+ ({prefix}\w*)\([^()]*\) \{{", _flat(output)))
    assert called and called <= defined


@pytest.mark.parametrize("target", TARGETS)
def test_calls_in_a_template_constructor_are_instantiated(tmp_path, target):
    output = _translate(tmp_path, LOADER, target)
    _assert_calls_are_defined(output, "bytes_per_word")
    assert "16 / 8" in output


def test_constructor_calls_compile_as_hlsl(tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    shader = tmp_path / "out.hlsl"
    shader.write_text(_translate(tmp_path, LOADER, "directx"))
    completed = subprocess.run(
        [dxc, "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain", str(shader)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("target", TARGETS)
def test_plain_structure_and_default_member_initializers(tmp_path, target):
    source = """
template <int width> short bytes_of() { return width / 8; }
template <typename T> T twice(T a) { return a + a; }
struct Plain {
  int stride; int pitch; float g;
  Plain(int ld) thread : stride(ld * bytes_of<32>()), pitch(twice(ld)) { g = twice<float>(1.5f); }
};
struct Defaults { int a = bytes_of<24>(); int b = twice(3); };
kernel void probe(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  Plain p(int(tid)); Defaults d; out[tid] = float(p.stride + p.pitch) + p.g + d.a + d.b;
}
"""
    output = _translate(tmp_path, source, target)
    _assert_calls_are_defined(output, "twice")
    _assert_calls_are_defined(output, "bytes_of")


@pytest.mark.parametrize("target", TARGETS)
def test_constructor_calls_select_the_overload_of_their_argument_types(
    tmp_path, target
):
    source = HALVES + """
struct In { float f; int i; };
struct Box {
  float a; int n; float w[2]; int e = half_of(7);
  Box(thread const In& in, device const float* p, int k) thread : a(half_of(in.f)), n(half_of(p[k])) {
    float y = 3; int m = half_of(n); a += half_of(y); w[0] = half_of(w[1]); n += half_of(this->n) + m;
  }
};
kernel void probe(device float* out [[buffer(0)]], const device float* q [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
  In in = {1.0, 2}; Box b(in, q, int(tid)); out[tid] = b.a + float(b.n) + b.w[0] + b.e;
}
"""
    output = _flat(_translate(tmp_path, source, target))
    assert "half_of_float(in_.f)" in output
    assert re.search(r"half_of_float\(\w+\[", output)
    assert "half_of_int(7)" in output
    assert "int m = half_of_int(crosstl_ctor_value.n);" in output
    assert "half_of_float(y)" in output
    assert "half_of_float(crosstl_ctor_value.w[1])" in output
    assert "half_of(" not in output


def test_each_structure_instance_gets_its_own_overload(tmp_path):
    source = HALVES + """
template <typename T> struct Box { T a; Box(T x) thread : a(half_of(x)) {} };
kernel void probe(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  Box<float> b(float(tid)); Box<int> c(int(tid)); out[tid] = b.a + float(c.a);
}
"""
    output = _flat(_translate(tmp_path, source, "metal"))
    assert "crosstl_ctor_value.a = float(half_of_float(x));" in output
    assert "crosstl_ctor_value.a = int(half_of_int(x));" in output


def test_a_member_name_does_not_type_a_name_outside_the_structure(tmp_path):
    source = HALVES + """
struct Box { float n; Box(float x) thread : n(half_of(x)) {} };
kernel void probe(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  int n = int(tid); Box b(1.0f); out[tid] = b.n + float(half_of(n));
}
"""
    output = _flat(_translate(tmp_path, source, "metal"))
    assert "float(half_of_int(n))" in output
