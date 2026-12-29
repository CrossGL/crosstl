"""Whole CUDA warp matrices with opaque fragment storage and 32 consecutive local invocations."""

import pytest

import crosstl
from crosstl.translator.codegen.cooperative_matrix_refusals import (
    CooperativeMatrixLoweringUnsupportedError,
)
from crosstl.translator.codegen.spirv_values import UnsupportedSPIRVFeatureError
from crosstl.translator.semantics.subgroup_matrices import (
    SubgroupMatrixUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values


def _program(m, n):
    # Two warps in a 3D workgroup. A is in row-major order, B and C in column-major order.
    return f"""
@compute
@workgroup_size(8, 2, 4)
fn eval(
    @group(0) @binding(0) var<storage, read> A: array<f16>,
    @group(0) @binding(1) var<storage, read> B: array<f16>,
    @group(0) @binding(2) var<storage, read_write> C: array<f32>
) {{
    var warp: u32 = gl_LocalInvocationIndex / 32u;
    var a: CooperativeMatrix<f16, {m}, 16, subgroup, matrix_a, unspecified, unspecified, 32, unspecified, cuda_wmma>;
    var b: CooperativeMatrix<f16, 16, {n}, subgroup, matrix_b, unspecified, unspecified, 32, unspecified, cuda_wmma>;
    var c: CooperativeMatrix<f32, {m}, {n}, subgroup, accumulator, unspecified, unspecified, 32, unspecified, cuda_wmma>;
    c = cooperative_matrix_fill(-0.5);
    cooperative_matrix_load(a, A + {m*16}u * warp, 16);
    cooperative_matrix_load(b, B + {n*16}u * warp, 16, 0, true);
    c = cooperative_matrix_multiply_accumulate(a, b, c);
    cooperative_matrix_store(C + {n*(m+8)}u * warp, c, {m+8}, 0, true);
}}
"""


@pytest.mark.parametrize(
    "m,n,target",
    [
        (8, 32, "vulkan"),
        (32, 8, "vulkan"),
        (16, 16, "vulkan"),
        (16, 16, "opengl"),
        (16, 16, "directx"),
        (16, 16, "wgsl"),
        (16, 16, "slang"),
    ],
)
def test_warps_distribute_distinct_tiles_independently_of_target_width(
    tmp_path, m, n, target
):
    a = [float(i * 3 % 7 - 2) for i in range(2 * m * 16)]
    b = [float(i * 5 % 11 - 3) for i in range(2 * n * 16)]
    stride = m + 8
    guard = -16384.0
    expected = [guard] * (2 * n * stride + 2)
    for warp in range(2):
        for row in range(m):
            for col in range(n):
                left = (warp * m + row) * 16
                right = (warp * n + col) * 16
                expected[(warp * n + col) * stride + row] = -0.5 + sum(
                    a[left + k] * b[right + k] for k in range(16)
                )
    half = "e" if target in {"directx", "slang"} else "f"
    left, right, output = kernel_values(
        tmp_path,
        _program(m, n),
        target,
        [(half, a), (half, b), ("f", [guard] * len(expected))],
        1,
        suffix=".cgl",
    )
    assert (left, right) == (a, b)
    assert output == expected


def _emit(tmp_path, source, target):
    path = tmp_path / "matrix.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_each_lane_reads_eight_rows_and_one_column(tmp_path):
    code = _emit(tmp_path, _program(16, 16), "opengl")
    for count in (128, 16, 8):
        assert f"elements[{count}]" in code
    assert "elements[256]" not in code
    assert "gl_LocalInvocationIndex" in code


@pytest.mark.parametrize(
    "before,after",
    [
        ("32, unspecified, cuda_wmma", "16, unspecified, cuda_wmma"),
        ("32, unspecified, cuda_wmma", "32, 8, cuda_wmma"),
        (
            "unspecified, 32, unspecified, cuda_wmma",
            "dense, 32, unspecified, cuda_wmma",
        ),
        ("cuda_wmma", "unknown"),
        ("matrix_a,", "matrix_a_other,"),
    ],
)
def test_other_contracts_still_refuse(tmp_path, before, after):
    source = _program(16, 16)
    assert before in source
    with pytest.raises(CooperativeMatrixLoweringUnsupportedError):
        _emit(tmp_path, source.replace(before, after), "wgsl")


def test_mixed_provenance_keeps_the_fragment_contract(tmp_path):
    source = _program(16, 16).replace("cuda_wmma", "an_opaque_mapping", 1)
    with pytest.raises(CooperativeMatrixLoweringUnsupportedError):
        _emit(tmp_path, source, "wgsl")


def test_explicit_khr_matrix_profile_keeps_its_own_requirements(tmp_path):
    with pytest.raises(UnsupportedSPIRVFeatureError, match="cooperative-matrix"):
        _emit(tmp_path, _program(16, 16), "vulkan-khr-cooperative-matrix")


def test_swapped_factors_are_not_a_matching_product(tmp_path):
    source = _program(16, 16).replace("_accumulate(a, b, c)", "_accumulate(b, a, c)")
    with pytest.raises(SubgroupMatrixUnsupportedError, match="incompatible fragments"):
        _emit(tmp_path, source, "wgsl")
