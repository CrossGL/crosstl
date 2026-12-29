"""C++ function names in CUDA and HIP diagnostics survive specialization and extraction."""

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused, HipImportRefused
from crosstl.translator.codegen.hlsl_refusals import DirectXLoweringRefused
from crosstl.translator.semantics import (
    DebugPrintfUnsupportedError,
    UndeclaredIdentifierError,
)
from tests.kernel_value_helpers import kernel_values

pytestmark = pytest.mark.parametrize("suffix", [".cu", ".hip"])

_SOURCE = """
#include <cstdio>
#define HERE __FUNCTION__
template<int N> __device__ int tile(int i) {
    if (i == N) printf(__func__);
    return i + N;
}
struct Tile {
    static __device__ int value(int i) {
        if (i == 3) printf(HERE);
        return 2 * i;
    }
};
namespace named {
__device__ int local(int i) {
    if (i == 8) printf(__func__);
    return 3 * i;
}
}
__global__ void process(int *out) {
    int i = int(threadIdx.x);
    auto next = [] __device__ (int x) {
        if (x == 2) printf(__func__);
        return x+1;
    };
    if (i == 5) printf(__FUNCTION__);
    out[i] = next(i) + named::local(i) + Tile::value(i) + tile<7>(i);
}
"""
_LAUNCH = {"threadgroup_size": (64, 1, 1)}


def _translate(tmp_path, suffix, target, source=_SOURCE):
    path = tmp_path / f"names{suffix}"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=_LAUNCH
    )


@pytest.mark.parametrize(
    "target, prefix",
    [
        ("cgl", "printf("),
        ("directx", "printf("),
        ("vulkan", "OpString "),
        ("opengl", "debugPrintfEXT("),
        ("metal", "os_log_default.log("),
    ],
)
def test_the_printed_name_precedes_specialization_and_extraction(
    tmp_path, suffix, target, prefix
):
    code = _translate(tmp_path, suffix, target)
    for name in ("value", "tile", "local", "operator()", "process"):
        assert f'{prefix}"{name}"' in code
    assert "__func__" not in code
    assert "__FUNCTION__" not in code


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_printing_the_source_names_keeps_kernel_results(tmp_path, suffix, target):
    (out,) = kernel_values(
        tmp_path,
        _SOURCE,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=suffix,
        source_options=_LAUNCH,
    )
    assert out == [7 * i + 8 for i in range(64)] + [-77] * 4


@pytest.mark.parametrize("record", ["sample", "vec3"])
def test_a_renamed_record_prints_its_original_constructor_name(
    tmp_path, suffix, record
):
    # The type must avoid both a CrossGL keyword and a name already taken in the source.
    source = """
struct Record {
    int x;
    __device__ Record(int i) : x(i) { printf(__FUNCTION__); }
    __device__ operator float() { printf(__func__); return float(x); }
};
__global__ void run(float *out) {
    int Record_ = 8;
    Record s(3);
    out[threadIdx.x] = float(s) + Record_;
}
""".replace("Record", record)
    code = _translate(tmp_path, suffix, "cgl", source)
    assert f'printf("{record}")' in code
    assert 'printf("operator float")' in code


def test_a_nested_constructor_keeps_its_unqualified_name(tmp_path, suffix):
    source = """
struct Envelope {
    struct sample {
        int value;
        __device__ sample(int n) : value(n) { printf(__func__); }
    };
    int extra;
};
__global__ void run(int *out) {
    int sample_ = 4;
    Envelope::sample s(3);
    out[threadIdx.x] = s.value + sample_;
}
"""
    assert 'printf("sample")' in _translate(tmp_path, suffix, "cgl", source)


def test_template_diagnostics_still_depend_on_the_selected_path(tmp_path, suffix):
    source = """
#define NO_DEVICE_CODE no_device_code(__FUNCTION__)
__device__ void no_device_code(const char *name) { printf("%s", name); }
template<int width> __device__ int apply(int i) {
    if (width % 8 != 0) { NO_DEVICE_CODE; return -1; }
    return i*3;
}
__global__ void run(int *out) { out[threadIdx.x] = apply<8>(threadIdx.x); }
"""
    # Candle's ordinary if has a valid source name even before the target knows its condition.
    assert 'no_device_code("apply")' in _translate(tmp_path, suffix, "cgl", source)
    supported = _translate(tmp_path, suffix, "directx", source)
    assert "no_device_code" not in supported
    assert "i * 3" in supported
    with pytest.raises(DirectXLoweringRefused, match="no_device_code"):
        _translate(tmp_path, suffix, "directx", source.replace("apply<8>", "apply<7>"))


def test_an_explicit_specialization_omits_template_arguments(tmp_path, suffix):
    source = """
template<typename T> __device__ int square(T x) { return x*x; }
template<> __device__ int square<int>(int x) {
    printf(__func__);
    return x*x;
}
__global__ void run(int *out) { out[threadIdx.x] = square<int>(2); }
"""
    assert 'printf("square")' in _translate(tmp_path, suffix, "cgl", source)


def test_only_predefined_expressions_are_replaced(tmp_path, suffix):
    source = """
struct State { int __func__; int __FUNCTION__; };
__global__ void run(int *out) {
    State state = {42, 9};
    printf("__func__ __FUNCTION__");
    printf(__FUNCTION__);
    out[threadIdx.x] = state.__func__ + state.__FUNCTION__;
}
"""
    code = _translate(tmp_path, suffix, "cgl", source)
    assert 'printf("__func__ __FUNCTION__")' in code
    assert 'printf("run")' in code
    assert "state.__func__ + state.__FUNCTION__" in code


def test_unknown_names_and_unsupported_debug_print_still_fail(tmp_path, suffix):
    with pytest.raises(UndeclaredIdentifierError, match="__FUNCTIONAL__"):
        _translate(
            tmp_path,
            suffix,
            "directx",
            _SOURCE.replace("printf(__FUNCTION__)", "printf(__FUNCTIONAL__)"),
        )
    with pytest.raises(DebugPrintfUnsupportedError):
        _translate(tmp_path, suffix, "wgsl")


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_the_name_is_a_terminated_char_array(tmp_path, suffix, target):
    source = """
__global__ void process(int *out) {
    int i = int(threadIdx.x);
    constexpr int last = 6;
    int bytes = int(sizeof __FUNCTION__) + int(sizeof(__func__));
    int element_size = int(sizeof(__func__[i++]));
    int first = int(__func__[0]), final = int(__FUNCTION__[last]);
    int terminator = int(__func__[sizeof(__func__) - 1]);
    out[i] = i + bytes + element_size + first + 2 * final + terminator;
}
"""
    (out,) = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=suffix,
        source_options=_LAUNCH,
    )
    bias = 2 * len(b"process\0") + 1 + ord("p") + 2 * ord("s")
    assert out == [i + bias for i in range(64)] + [-77] * 4


@pytest.mark.parametrize("index", ["-1", "8", "threadIdx.x"])
def test_only_in_bounds_constant_subscripts_are_emitted(tmp_path, suffix, index):
    source = """
__global__ void process(int *out) {
    out[threadIdx.x] = int(__FUNCTION__[INDEX]);
}
""".replace("INDEX", index)
    error = CudaImportRefused if suffix == ".cu" else HipImportRefused
    with pytest.raises(error, match="in-bounds constant subscript"):
        _translate(tmp_path, suffix, "directx", source)
