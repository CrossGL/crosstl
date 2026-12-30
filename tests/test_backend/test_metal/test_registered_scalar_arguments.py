"""User calls that take scalar arguments from a registered Metal representation."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.aggregate_scalar_conversions import registered_scalar_fields
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering

SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <typename T>
struct complex_t {
    T real;
    T imag;
    complex_t(T x, T y) : real(x), imag(y) {}
    template <typename U>
    constexpr operator U() const thread {return static_cast<U>(real);}
    template <typename U>
    constexpr operator U() const device {return static_cast<U>(real);}
};
template <typename In, typename Out>
struct Scale {
    float alpha;
    float beta;
    Scale(float a, float b) thread : alpha(a), beta(b) {}
    static Out apply(In x) {return static_cast<Out>(x);}
    Out apply(In x, Out c) const thread {return static_cast<Out>(alpha*x + beta*c);}
};
float twice(float f) {return f+f;}
kernel void probe(device const complex_t<float>* src [[buffer(0)]],
                  device float* dst [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    Scale<float,float> op(2.0f, 3.0f);
    complex_t<float> x = src[tid];
    dst[tid] = op.apply(complex_t<float>(x.real, x.imag), src[tid+1]) + twice(x);
}
"""


def _translate(tmp_path, target, source=SOURCE):
    path = tmp_path / "probe.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize(
    "target",
    ["metal", "directx", "opengl", "wgsl", "opencl", "rust", "slang", "cuda", "hip"],
)
def test_registered_arguments_select_the_scalar_field_once(tmp_path, target):
    code = _translate(tmp_path, target)
    store = next(
        line for line in code.splitlines() if "dst[" in line and "twice(" in line
    )
    # The argument list holds a temporary, a device load and a local value.
    # The constructor itself reads x.real once and x.imag once.
    assert store.count(".real") == 4
    assert store.count(".imag") == 1
    assert store.count("crosstl_ctor_complex_t_float_1(") == 1


@pytest.mark.parametrize(
    "overload",
    [
        "float twice(int f) {return float(f);}",
        "float twice(int f, float offset=1.0f) {return float(f)-offset;}",
        "template <typename T> float twice(T x) {return x.imag;}",
    ],
)
def test_other_viable_signatures_prevent_forcing_a_scalar_argument(tmp_path, overload):
    source = SOURCE.replace("float twice(float f)", overload + "\nfloat twice(float f)")
    # The template is the better match, and CrossGL output calls its instance by name.
    call = r" \+ twice(_complex_t_float)?\(x\)"
    assert re.search(call, _translate(tmp_path, "cgl", source))


def test_exact_class_overload_wins(tmp_path):
    source = SOURCE.replace(
        "float twice(float f)",
        "float twice(complex_t<float> f) { return f.imag; }\nfloat twice(float f)",
    )
    assert " + twice(x)" in _translate(tmp_path, "metal", source)


@pytest.mark.parametrize(
    "members",
    [
        {"real": "float", "imag": "float", "extra": "float"},
        {"imag": "float", "real": "float"},
        {"real": "half", "imag": "half"},
    ],
)
def test_registered_name_alone_cannot_select_a_payload(members):
    assert registered_scalar_fields({"complex_t_float": members}) == {}


def test_same_layout_without_the_registered_name_is_not_a_complex_value():
    assert registered_scalar_fields({"Pair": {"real": "float", "imag": "float"}}) == {}


def test_an_ordinary_operator_takes_precedence(tmp_path):
    source = SOURCE.replace(
        "template <typename U>\n    constexpr operator U() const thread {return static_cast<U>(real);}",
        "operator float() const thread {return imag;}",
    )
    assert "twice(complex_t_float__operator_float(x))" in _translate(
        tmp_path, "cgl", source
    )


LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "wgsl": "wgsl", "vulkan": None}


@pytest.mark.parametrize("target", LANGUAGES)
def test_complex_arguments_compute_with_real_components(tmp_path, target):
    language = LANGUAGES[target]
    if not shutil.which("spirv-as") or language and not lowering.can_lower(language):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _translate(tmp_path, target)
    if language:
        assembly = execution.as_spirv(language, assembly)
    data = [1.5, 42.0, -2.0, 9.5, 0.25, -91.0, 3.0, 10.0]
    guard = 170.5
    buffers = [("f", data), ("f", [-125.0] * 3 + [guard])]
    unchanged, written = _run(tmp_path, env, assembly, buffers, groups=3)
    assert unchanged == data
    # Each lane writes 2*x.real + 3*next.real + twice(x.real).
    assert written == [0.0, -7.25, 10.0, guard]


def test_original_and_translated_epilogue_compile_on_metal(tmp_path):
    if not shutil.which("xcrun"):
        pytest.skip("xcrun is not installed")
    if subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    ).returncode:
        pytest.skip("the Metal compiler is not installed")
    generated = _translate(tmp_path, "metal")
    for name, code in [("source", SOURCE), ("output", generated)]:
        path = tmp_path / f"{name}.metal"
        path.write_text(code, encoding="utf-8")
        subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-c",
                str(path),
                "-o",
                str(path.with_suffix(".air")),
            ],
            check=True,
            timeout=120,
        )
