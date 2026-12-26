"""``atomicAdd(double*, double)`` of CUDA and HIP, which most targets write as exchanges of 64-bit integers."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

HELPERS = """
__device__ void bump(double *p, double v) { atomicAdd(p + 2, v); double* q = p; q++; atomicAdd(q, v); }
__device__ double most(const double *p, int n) { double m = p[0]; for (int i = 1; i < n; i++) m = fmax(m, p[i]); return m; }
__global__ void k(double* o, const double* a) { int i = blockIdx.x; """
# What four groups leave in ``o``, which holds 1.5 in all places before; ``a`` is 0.25, 0.5, 1, 2.
CASES = {
    "one element": ("atomicAdd(o, a[i]);", [5.25] + [1.5] * 7),
    "helper": ("bump(o + 1, a[i]);", [1.5, 1.5, 5.25, 5.25] + [1.5] * 4),
    "other uses": (
        "o[i + 4] = 2; atomicAdd(&o[i], a[i]); o[i + 4] += a[i] * 3;",
        [1.75, 2.0, 2.5, 3.5, 2.75, 3.5, 5.0, 8.0],
    ),
    "result": (
        "double was = atomicAdd(&o[i], a[i]); o[i + 4] = was + most(o + 7, 1) * 0;",
        [1.75, 2.0, 2.5, 3.5, 1.5, 1.5, 1.5, 1.5],
    ),
    "chosen pointer": (
        "double* p = (i & 1) ? o + 1 : o; atomicAdd(p, a[i]);",
        [2.75, 4.0] + [1.5] * 6,
    ),
    "moved pointer": (
        "for (double* p = o; p != o + 3; ++p) { atomicAdd(p, a[i]); }",
        [5.25] * 3 + [1.5] * 5,
    ),
    "difference": ("atomicSub(&o[0], a[i]);", [-2.25] + [1.5] * 7),
}


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "rust", "vulkan"])
@pytest.mark.parametrize("name", CASES)
def test_values(tmp_path, name, target):
    body, expected = CASES[name]
    buffers = [("d", [1.5] * 8), ("d", [0.25, 0.5, 1.0, 2.0])]
    source = HELPERS + body + " }"
    values = kernel_values(tmp_path, source, target, buffers, 4, suffix=".cu")
    assert values[0] == expected


def translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


SUBTRACT = (
    "__global__ void k(float* o, const float* a) { atomicSub(o + 1, a[blockIdx.x]); }"
)


@pytest.mark.parametrize("target", ["opengl", "slang", "rust", "vulkan", "wgsl"])
def test_a_subtraction_from_floats(tmp_path, target):
    buffers = [("f", [1.5, 8.0]), ("f", [0.25, 0.5, 1.0, 2.0])]
    values = kernel_values(tmp_path, SUBTRACT, target, buffers, 4, suffix=".cu")
    assert values[0] == [1.5, 4.25]


def test_a_subtraction_from_floats_adds_the_negative(tmp_path):
    # DXC's SPIR-V output has no exchange of floats, so the HLSL text is compared.
    path = tmp_path / "program.cu"
    codes = []
    for source in (SUBTRACT, SUBTRACT.replace("Sub(o + 1, ", "Add(o + 1, -")):
        path.write_text(source)
        codes.append(
            crosstl.translate(str(path), backend="directx", format_output=False)
        )
    assert codes[0] == codes[1]


@pytest.mark.parametrize(
    "target, reason",
    [
        ("opengl", "logical-storage-reference-escape"),
        ("directx", "requires a scalar int or uint target, got double"),
    ],
)
def test_a_reference_to_an_element_keeps_the_refusal(tmp_path, target, reason):
    source = (
        "__device__ void set(double& r, double v) { r = v; }\n"
        "__global__ void k(double* o, double v) { set(o[1], v); atomicAdd(o, v); }"
    )
    path = tmp_path / "program.cu"
    path.write_text(source)
    with pytest.raises(ValueError, match=reason):
        crosstl.translate(str(path), backend=target, format_output=False)
