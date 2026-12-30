"""Metal classes that convert to scalars: conversion operator templates, conditions, arguments and subscripts."""

import re
import shutil

import pytest

import crosstl
from crosstl.backend.Metal.aggregate_scalar_conversions import drop_unused_conversions
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalSourceOverloadResolutionError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering


def test_unused_conversion_chain_preserves_exact_names_and_live_cycles():
    functions = [
        ("Box__operator_int", "return 1;"),
        ("Box__operator_uint", "return Box__operator_int();"),
        ("Box__operator_uint2", "return 2;"),
        ("Box__operator_half", "return Box__operator_float();"),
        ("Box__operator_float", "return Box__operator_half();"),
    ]
    written = {name: f"int {name}() {{ {body} }}\n" for name, body in functions}
    entry = "int entry() { return Box__operator_uint2() + OtherBox__operator_uint(); }"
    keep = {name: written[name] for name, _ in functions[2:]}
    code = "".join(written.values()) + entry
    assert drop_unused_conversions(code, written) == "".join(keep.values()) + entry
    assert written == keep


def test_qualified_conversion_spelling_counts_its_unqualified_name():
    written = {"S::convert": "int S::convert();", "convert": "int convert();"}
    code = "int S::convert(); int convert(); int x = S::convert();"
    assert drop_unused_conversions(code, written) == code
    assert list(written) == ["S::convert", "convert"]


VALUE = """
struct Value {
  float real;
  float imag;
  template <typename T>
  constexpr operator T() const { return static_cast<T>(real); }
};
"""
FLAG = """
struct Flag {
  uint id;
  explicit operator bool() const { return id != 0u; }
  operator uint() const { return id * 4u; }
};
"""


def _translate(tmp_path, declarations, body, target="cgl"):
    path = tmp_path / "convert.metal"
    path.write_text(f"""#include <metal_stdlib>
using namespace metal;
{declarations}
kernel void convert(device float* out [[buffer(0)]], device const float* in [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {{
{body}
}}
""")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_conversion_template_gives_the_type_each_use_asks_for(tmp_path):
    code = _translate(
        tmp_path,
        VALUE,
        "Value v{in[i], 0.0f}; int n = v; out[i] = static_cast<float>(v) + float(n); if (v) out[i] += 1.0f;",
    )
    assert "int n = Value__operator_int(v);" in code
    assert "Value__operator_float(v) + float(n)" in code
    assert "if (Value__operator_bool(v))" in code
    assert set(re.findall(r"(\w+) Value__operator_\w+\(in", code)) == {
        "bool",
        "float",
        "int",
    }


def test_only_the_conversions_in_use_are_written(tmp_path):
    code = _translate(
        tmp_path, VALUE, "Value v{in[i], 0.0f}; uint n = i; out[i] = v; out[n] = 0.0f;"
    )
    assert re.findall(r"(\w+) Value__operator_\w+\(in", code) == ["float"]


def test_a_buffer_element_converts(tmp_path):
    code = _translate(
        tmp_path,
        VALUE,
        "device const Value* values = (device const Value*)in; out[i] = static_cast<bool>(values[i]) ? 1.0f : 2.0f;",
    )
    assert "Value__operator_bool(" in code


@pytest.mark.parametrize(
    "parameters",
    [
        "typename T, typename = metal::enable_if_t<metal::is_floating_point_v<T>>",
        "typename T, typename = typename metal::enable_if<metal::is_floating_point_v<T>>::type",
        "typename T, metal::enable_if_t<metal::is_floating_point_v<T>, bool> = true",
    ],
)
def test_an_ordinary_operator_covers_what_the_constraints_exclude(tmp_path, parameters):
    value = (
        f"struct Value {{ float real; template <{parameters}> operator T() const {{ return T(real); }} "
        "operator int() const { return int(real) + 1; } };"
    )
    code = _translate(
        tmp_path, value, "Value v{in[i]}; float f = v; int n = v; out[i] = f + n;"
    )
    assert "float f = Value__operator_float(v);" in code
    assert "int n = Value__operator_int(v);" in code
    assert "return int(self.real) + 1;" in code
    assert "return int(self.real);" not in code


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("if (flag) out[i] = 1.0f;", "if (Flag__operator_bool(flag))"),
        ("while (!flag) flag.id++;", "while ((!Flag__operator_bool(flag)))"),
        ("do { flag.id--; } while (flag);", "while (Flag__operator_bool(flag))"),
        ("for (; flag;) flag.id--;", "; Flag__operator_bool(flag); "),
        ("if (i > 2u && flag) out[i] = 1.0f;", "i > 2u && Flag__operator_bool(flag)"),
        ("out[i] = flag ? 1.0f : 2.0f;", "Flag__operator_bool(flag) ? 1.0f : 2.0f"),
        (
            "thread Flag* at = &flag; if (*at) out[i] = 1.0f;",
            "if (Flag__operator_bool(",
        ),
        # Only the operator that is not explicit converts without a cast.
        ("float x = flag; out[i] = x;", "float x = float(Flag__operator_uint(flag));"),
        ("out[i] = in[flag];", "Flag__operator_uint(flag))"),
        ("out[i] = -flag;", "(-Flag__operator_uint(flag))"),
        ("out[i] = twice(flag);", "twice(float(Flag__operator_uint(flag)))"),
        ("out[i] = flag + 1u;", "Flag__operator_uint(flag) + 1u"),
        ("out[i] = flag;", "buffer_store(out_, i, float(Flag__operator_uint(flag)))"),
        ("out[i] += flag;", "out_[i] += Flag__operator_uint(flag)"),
        (
            "float4 w = 0.0f; w[i] = flag; out[i] = w.x;",
            "float(Flag__operator_uint(flag))",
        ),
    ],
)
def test_a_class_converts_where_the_source_needs_a_scalar(
    tmp_path, statement, expected
):
    code = _translate(
        tmp_path,
        FLAG + "float twice(float x) { return x * 2.0f; }",
        f"Flag flag{{i}}; {statement}",
    )
    assert expected in code


def test_a_conversion_that_c_plus_plus_ranks_is_refused(tmp_path):
    value = (
        "struct Value { float real; operator int() const { return int(real); } "
        "operator float() const { return real; } };"
    )
    with pytest.raises(
        MetalSourceOverloadResolutionError, match="none returns the target type exactly"
    ):
        _translate(tmp_path, value, "Value v{in[i]}; half h = v; out[i] = h;")


EVERYWHERE = """
struct Value {
  float real;
  float imag;
  template <typename T, typename = metal::enable_if_t<metal::is_floating_point_v<T> || metal::is_same_v<T, bool>>>
  constexpr operator T() const { return static_cast<T>(real); }
  constexpr operator int() const { return int(imag); }
};
template <typename S> struct Box {
  S v;
  template <typename U> operator U() const { return U(v) + U(1); }
};
float half_of(float x) { return x * 0.5f; }
float give(thread const Value& v) { return v; }
""" + FLAG
BODY = """
  Value v{in[i], in[i] + 3.0f};
  Box<float> b{in[i] * 2.0f};
  Flag h{i % 3u};
  float a = v;
  int k = v;
  float r = give(v) + half_of(v);
  r += static_cast<float>(b) + float(int(b));
  if (h) r += 10.0f;
  if (!h) r += 20.0f;
  r += h ? 0.25f : 0.5f;
  if (v && i > 1u) r += 100.0f;
  float table[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  r += table[h];
  uint n = 0u;
  while (h) { h.id -= 1u; n++; }
  float4 w = float4(0.0f);
  w.x = v;
  out[i] = r + a * 1000.0f + float(k) * 7.0f + float(n) + w.x;
"""


def _expected(index, value):
    flag, box = index % 3, value * 2
    result = value + value * 0.5 + (box + 1) + (int(box) + 1)
    result += (10 if flag else 20) + (0.25 if flag else 0.5)
    result += 100 if value and index > 1 else 0
    return result + flag * 4 + value * 1000 + int(value + 3) * 7 + flag + value


LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "wgsl": "wgsl", "vulkan": None}


@pytest.mark.parametrize("target", LANGUAGES)
def test_the_conversions_compute_what_their_bodies_say(tmp_path, target):
    language = LANGUAGES[target]
    if not shutil.which("spirv-as") or language and not lowering.can_lower(language):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _translate(tmp_path, EVERYWHERE, BODY, target)
    if language:
        assembly = execution.as_spirv(language, assembly)
    values = [0.0, 1.5, 2.0, -1.0, 0.25, -7.5]
    buffers = [("f", [0.0] * 6), ("f", values)]
    written, _ = _run(tmp_path, env, assembly, buffers, groups=6)
    assert written == pytest.approx(
        [_expected(index, value) for index, value in enumerate(values)]
    )


SPACES = """
struct Pair {
  float lead;
  float rest;
  operator float() const thread { return lead; }
  operator float() const device { return lead + 100.0f; }
};
struct complex64_t {
  float real;
  float imag;
  template <typename U, typename = typename enable_if<is_arithmetic_v<U>>::type>
  operator U() const thread { return static_cast<U>(real); }
  template <typename U, typename = typename enable_if<is_arithmetic_v<U>>::type>
  operator U() const device { return static_cast<U>(real); }
};
struct Scale {
  float factor;
  static float apply(float x) { return x; }
  float apply(float x, float y) const thread { return x * factor + y; }
};
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_conversion_operators_of_each_address_space(tmp_path, target):
    values = kernel_values(
        tmp_path,
        f"""#include <metal_stdlib>
using namespace metal;
{SPACES}
kernel void convert(device Pair* pairs [[buffer(0)]], device complex64_t* numbers [[buffer(1)]],
                    device float* out [[buffer(2)]]) {{
  Scale scale{{2.0f}};
  Pair local = pairs[0];
  float stored = pairs[0];
  float copied = local;
  out[0] = stored;
  out[1] = copied;
  out[2] = scale.apply(pairs[1], local);
  out[3] = Scale::apply(pairs[1]);
  float number = numbers[1];
  complex64_t sum{{numbers[0].real + 5.0f, 9.0f}};
  out[4] = number;
  out[5] = scale.apply(sum, numbers[1]);
  out[6] = Scale::apply(numbers[1]);
}}
""",
        target,
        [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [5.0, 6.0, 7.0, 8.0]), ("f", [0.0] * 7)],
        1,
    )
    assert values[2] == [101.0, 1.0, 207.0, 103.0, 7.0, 27.0, 7.0]


def test_metal_output_converts_every_structure_it_passes_as_a_number(tmp_path):
    code = _translate(
        tmp_path,
        SPACES,
        "device complex64_t* n = (device complex64_t*)out; Scale scale{2.0f}; out[4] = scale.apply(n[0], n[1]);",
        "metal",
    )
    assert re.search(r"apply\(scale, [^;]*\.real, [^;]*\.real\);", code)


# A complex number, as in MLX: its conversions are written for each address space. ``Axpby<float, float>`` in MLX's
# matrix products takes one for each of its ``float`` parameters, which gives the real part.
COMPLEX = """
#include <metal_stdlib>
using namespace metal;
template <typename T> struct NAME {
  T real; T imag;
  constexpr NAME(T r, T i) thread : real(r), imag(i) {}
  template <typename U, typename = typename enable_if<is_convertible_v<U, T>>::type>
  constexpr NAME(U x) thread : real(static_cast<T>(x)), imag(0) {}
  template <typename U, typename = typename enable_if<is_convertible_v<T, U>>::type>
  constexpr operator U() const thread { return static_cast<U>(real); }
  template <typename U, typename = typename enable_if<is_convertible_v<T, U>>::type>
  constexpr operator U() const device { return static_cast<U>(real); }
};
using complex64_t = NAME<float>;
template <typename O, typename I> struct Axpby {
  const float alpha; const float beta;
  Axpby(const float a, const float b) thread : alpha(a), beta(b) {}
  static O apply(I x) { return static_cast<O>(x); }
  O apply(I x, O c) const thread { return static_cast<O>(x * static_cast<I>(alpha) + (static_cast<O>(beta) * c)); }
};
float twice(float x) { return x * 2; }
int whole(int x) { return x; }
kernel void go(const device complex64_t* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  const Axpby<float, float> op(3, 2);
  complex64_t out = op.apply(complex64_t(s[0].real, 7), s[1]);
  d[0] = out.real; d[1] = out.imag;
  d[2] = twice(s[1]) + whole(s[2]);
  float real = s[2]; d[3] = real;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", ["complex_t", "pair"])
def test_a_complex_argument_gives_its_real_part(tmp_path, name, target):
    source = COMPLEX.replace("NAME", name)
    buffers = [("f", [1.0, 9.0, 4.0, 9.0, 5.5, 9.0]), ("f", [0.0] * 4)]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert [*written] == [1 * 3 + 2 * 4, 0, 13, 5.5]
