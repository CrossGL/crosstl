"""``atomicAdd(double*, double)`` of CUDA and HIP, which most targets write as exchanges of 64-bit integers."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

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
    if (name, target) == ("difference", "vulkan"):
        pytest.skip("SPIR-V has an instruction for the addition of floats only")
    body, expected = CASES[name]
    buffers = [("d", [1.5] * 8), ("d", [0.25, 0.5, 1.0, 2.0])]
    source = HELPERS + body + " }"
    values = kernel_values(tmp_path, source, target, buffers, 4, suffix=".cu")
    assert values[0] == expected


def translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "target, reason",
    [
        ("opengl", "atomicAdd has no overload for a double"),
        ("directx", "requires a scalar int or uint target, got double"),
    ],
)
def test_a_reference_to_an_element_keeps_the_refusal(tmp_path, target, reason):
    source = (
        "__device__ void set(double& r, double v) { r = v; }\n"
        "__global__ void k(double* o, double v) { set(o[1], v); atomicAdd(o, v); }"
    )
    with pytest.raises(ValueError, match=reason):
        translate(tmp_path, source, target)


def test_glsl_keeps_the_function_of_its_extension(tmp_path):
    source = """#version 450
#extension GL_EXT_shader_atomic_float : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Sums { double sums[]; };
void main() { atomicAdd(sums[0], double(gl_GlobalInvocationID.x)); }
"""
    code = translate(tmp_path, source, "opengl", ".comp")
    assert "GL_EXT_shader_atomic_float" in code and "atomicAdd(" in code
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log


def test_shared_doubles_of_an_opengl_program(tmp_path):
    source = """
shader main {
    RWStructuredBuffer<double> result;
    workgroup f64 sums[4];
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        void main() {
            sums[gl_LocalInvocationID.x] = 0.5;
            barrier();
            atomicAdd(sums[1], double(gl_LocalInvocationID.x));
            barrier();
            result[gl_LocalInvocationID.x] = sums[gl_LocalInvocationID.x];
        }
    }
}
"""
    code = translate(tmp_path, source, "opengl", ".cgl")
    assert "shared int64_t sums[4]" in code
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log
