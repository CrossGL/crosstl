"""Globally qualified extrema can select user functions before float conversion."""

import shutil
import struct

import pytest

import crosstl
from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_memory_views import _run, _vulkan_runtime

FUNCTIONS = """
__device__ float fminf(int x, int y) { return x * 2.0f + y; }
__device__ float fmaxf(int x, int y) { return x * 3.0f + y; }
"""
KERNEL = """
extern "C" __global__ void check(const int* a, const int* b, float* out) {
    unsigned i = threadIdx.x;
    out[i + 1] = fminf(a[i], b[i]);
    out[i + 65] = ::fminf(a[i], b[i]);
    out[i + 129] = fmaxf(a[i], b[i]);
    out[i + 193] = ::fmaxf(a[i], b[i]);
}
"""


def _code(tmp_path, suffix, source, target="cgl"):
    path = tmp_path / ("check." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_global_and_bare_calls_reach_the_same_definitions(tmp_path, suffix):
    for target in ("cgl", "metal"):
        code = _code(tmp_path, suffix, FUNCTIONS + KERNEL, target)
        for name in ("fminf", "fmaxf"):
            assert code.count(name + "(a[i], b[i])") == 2


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_namespace_member_is_not_a_global_overload(tmp_path, suffix):
    source = (
        "namespace local {"
        + FUNCTIONS
        + "}"
        + KERNEL.replace(" = fminf", " = local::fminf").replace(
            " = fmaxf", " = local::fmaxf"
        )
    )
    code = _code(tmp_path, suffix, source)
    for name in ("fmin", "fmax"):
        assert name + "f(a[i], b[i])" in code
        assert name + "(f32(a[i]), f32(b[i]))" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_exact_builtin_call_and_one_evaluation_of_each_overload_argument(
    tmp_path, suffix
):
    source = FUNCTIONS + """
    extern "C" __global__ void check(const int* a, const float* b, float* out) {
        unsigned i = threadIdx.x;
        unsigned j = i;
        out[i] = ::fminf(a[j++], 2);
        out[i + 64] = ::fmaxf(b[i], b[j]);
    }
    """
    code = _code(tmp_path, suffix, source)
    assert code.count("j++") == 1
    assert "fminf(a[(j++)], 2)" in code
    assert "fmax(b[i], b[j])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_explicit_float_casts_and_integer_arithmetic(tmp_path, suffix):
    source = FUNCTIONS + """
    extern "C" __global__ void check(const int* x, float* out) {
        unsigned i = threadIdx.x;
        int fminf = 5;
        out[i] = ::fminf(x[i] + x[i + 1], -fminf);
        out[i + 64] = ::fmaxf(float(x[i]), (float)x[i + 1]);
    }
    """
    code = _code(tmp_path, suffix, source)
    assert " = fminf(" in code
    assert " = fmax(" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_shadowed_local_does_not_silently_switch_to_the_library(tmp_path, suffix):
    source = FUNCTIONS + """
    extern "C" __global__ void check(const int* x, float* out) {
        unsigned i = threadIdx.x;
        int y = x[i];
        if (i) {
            float y = 0.5f;
            out[i] = ::fminf(y, 1.0f);
            return;
        }
        out[i] = ::fminf(y, x[i]);
    }
    """
    with pytest.raises(TranslationDiagnostic, match="global-math-overload-unsupported"):
        _code(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix,language", [("cu", "cuda"), ("hip", "hip")])
def test_global_calls_keep_all_four_results(tmp_path, suffix, language):
    path = tmp_path / ("check." + suffix)
    path.write_text(FUNCTIONS + KERNEL)
    target = ct._target_program(
        str(path),
        "vulkan",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    a = list(range(1, 65))
    b = list(range(115, 51, -1))
    words = [x * k + y for k in (2, 2, 3, 3) for x, y in zip(a, b)]
    guard = bytes.fromhex("d9eed610")
    inputs = [struct.pack("<64i", *x) + guard for x in (a, b)]
    output = guard + b"\x55" * (256 * 4) + guard
    results = _run(tmp_path, env, assembly, [*inputs, output])
    assert results == [*inputs, guard + struct.pack("<256f", *words) + guard]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "declaration,local,imports_global",
    [
        ("using local::fminf;", "", True),
        ("namespace choice = local; using choice::fminf;", "", True),
        ("using ::local::fminf;", "", True),
        ("using namespace local;", "", False),
        ("", "using local::fminf;", False),
    ],
)
def test_global_using_declaration_selects_only_the_imported_name(
    tmp_path, suffix, declaration, local, imports_global
):
    source = "namespace local {" + FUNCTIONS + "}" + declaration + """
    extern "C" __global__ void check(const int* a, const int* b, float* out) {
        LOCAL
        unsigned i = threadIdx.x;
        out[i] = ::fminf(a[i], b[i]);
        out[i+64] = ::fmaxf(a[i], b[i]);
        out[i+128] = ::fminf(float(a[i]), float(b[i]));
    }
    """.replace("LOCAL", local)
    code = _code(tmp_path, suffix, source)
    selected = "fminf(a[i], b[i])" if imports_global else "fmin(f32(a[i]), f32(b[i]))"
    assert "out[i] = " + selected in code
    assert "fmax(f32(a[i]), f32(b[i]))" in code
    assert " = fmin(f32(a[i]), f32(b[i]))" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_later_global_using_declaration_cannot_change_an_earlier_call(tmp_path, suffix):
    source = "namespace local {" + FUNCTIONS + "}" + """
    __device__ float before(int a,int b) { return ::fminf(a,b); }
    using local::fminf;
    extern "C" __global__ void check(const int* a, const int* b, float* out) {
        unsigned i = threadIdx.x;
        out[i] = before(a[i],b[i]);
        out[i+64] = ::fminf(a[i], b[i]);
    }
    """
    code = _code(tmp_path, suffix, source)
    assert "return fmin(f32(a), f32(b))" in code
    assert "fminf(a[i], b[i])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("forward", [False, True])
def test_global_overload_must_be_declared_at_the_call_site(tmp_path, suffix, forward):
    source = (
        ("__device__ float fminf(int, int);" if forward else "")
        + """
    __device__ float before(int a, int b) { return ::fminf(a, b); }
    """
        + FUNCTIONS
        + """
    extern "C" __global__ void check(const int* a, const int* b, float* out) {
        unsigned i = threadIdx.x;
        out[i] = before(a[i],b[i]);
        out[i+64] = ::fminf(a[i], b[i]);
    }
    """
    )
    code = _code(tmp_path, suffix, source)
    earlier = "fminf(a, b)" if forward else "fmin(f32(a), f32(b))"
    assert "return " + earlier in code
    assert "fminf(a[i], b[i])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_global_using_list_with_narrow_unary_and_mixed_types(tmp_path, suffix):
    source = (
        "namespace local {"
        + FUNCTIONS.replace("fmaxf(int x, int y)", "fmaxf(int x, float y)")
        + "}"
        + """
    using local::fminf, local::fmaxf;
    extern "C" __global__ void check(const int* a, const int* b, float* out) {
        unsigned i = threadIdx.x;
        out[i] = ::fminf(+(short)a[i], -(short)b[i]);
        out[i+64] = ::fmaxf(-a[i], float(b[i]));
    }
    """
    )
    code = _code(tmp_path, suffix, source)
    assert " = fminf((+i16(a[i])), (-i16(b[i])))" in code
    assert " = fmaxf((-a[i]), f32(b[i]))" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("result,outer", [("float", "fmin"), ("int", "fminf")])
def test_nested_calls_select_the_outer_function_by_actual_return_type(
    tmp_path, suffix, result, outer
):
    source = FUNCTIONS.replace("float fminf(int", result + " fminf(int32_t") + """
    extern "C" __global__ void check(const int* a, const int* b, float* out) {
        unsigned i = threadIdx.x;
        out[i] = ::fminf(::fminf(a[i], b[i]), ::fminf(b[i], a[i]));
    }
    """
    code = _code(tmp_path, suffix, source)
    assert " = " + outer + "(fminf(a[i], b[i]), fminf(b[i], a[i]))" in code
