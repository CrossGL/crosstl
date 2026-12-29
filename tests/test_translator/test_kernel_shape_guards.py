"""A template can report an unsupported tile width using a diagnostic the target cannot represent."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
static constexpr __device__ int maximum() { return 128; }
static constexpr __device__ int granularity(const int width) { return width >= 48 ? 16 : 8; }
__device__ void diagnostic(const char *file, int *out) { out[threadIdx.x] = int(file[0]); }

template<int Width> __global__ void compute(int *out) {
    if (Width > maximum() || Width % granularity(Width) != 0) {
        diagnostic(__FILE__, out);
        return;
    }
    out[threadIdx.x] = int(threadIdx.x) + Width;
}
template __global__ void compute<8>(int *);
"""
OPTIONS = {"threadgroup_size": (64, 1, 1)}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_supported_width_avoids_a_device_string(tmp_path, suffix, target):
    (result,) = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=suffix,
        source_options=OPTIONS,
    )
    assert list(result) == list(range(8, 72)) + [-77] * 4


def translate(tmp_path, suffix, source, target):
    path = tmp_path / f"shape{suffix}"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=OPTIONS
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_only_an_inactive_diagnostic_disappears_in_metal(tmp_path, suffix):
    code = translate(tmp_path, suffix, SOURCE, "metal")
    assert "diagnostic(" not in code and "kernel void" in code
    unsupported = SOURCE.replace("compute<8>", "compute<56>")
    with pytest.raises(TranslationDiagnostic, match="diagnostic"):
        translate(tmp_path, suffix, unsupported, "metal")


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "before, after",
    [
        ("compute<8>", "compute<160>"),
        ("Width > maximum()", "int(threadIdx.x) > maximum()"),
        ("Width > maximum()", "out[threadIdx.x]++ > maximum()"),
        # The addition wraps to 7. Unbounded arithmetic would conclude that the guard is false.
        ("Width > maximum()", "Width + 4294967295u < maximum()"),
        ("constexpr __device__ int maximum", "__device__ int maximum"),
        ("const int width", "const unsigned char width"),
        ("return 128;", "return int(128);"),
        (
            "static constexpr __device__ int granularity",
            "static __device__ int granularity(float v) { return 1; }\nstatic constexpr __device__ int granularity",
        ),
        ("    if (Width", "    int i = int(threadIdx.x);\n    if (Width"),
        ("    }\n    out[", "    } else { out[threadIdx.x] = 7; }\n    out["),
    ],
    ids=[
        "too-wide",
        "dynamic",
        "update",
        "wrap",
        "ordinary",
        "narrow",
        "cast",
        "overload",
        "later",
        "else",
    ],
)
def test_other_guards_retain_the_original_call(tmp_path, suffix, before, after):
    code = translate(tmp_path, suffix, SOURCE.replace(before, after), "cgl")
    assert 'diagnostic("' in code
