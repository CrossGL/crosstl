"""Static methods defined in CUDA and HIP header records."""

import pytest

import crosstl
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from tests.kernel_value_helpers import kernel_values

HEADER = """
static __device__ int step(int& x, int& y) {
    x += 5;
    y += 2;
    return x - y;
}
struct Tile {
    int x;
    static __device__ int pair(int* p) { return step(p[0], p[1]); }
    static __device__ int forward(int* p) { return pair(p); }
    static __device__ int keep(int a) { return a + 3; }
};
"""
KERNEL = """
__global__ void eval(int* data) {
    Tile t;
    data[0] = t.keep(data[0]);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_only_the_called_static_method_is_emitted(tmp_path, suffix):
    path = tmp_path / f"unit{suffix}"
    path.write_text(HEADER + KERNEL)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "Tile_keep(data[0])" in code
    assert "Tile_pair" not in code
    assert "Tile_forward" not in code
    assert "step(" not in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_a_live_static_method_runs_without_the_unused_functions(
    tmp_path, suffix, target
):
    (result,) = kernel_values(
        tmp_path, HEADER + KERNEL, target, [("i", [7, 11, 13])], 1, suffix=suffix
    )
    assert list(result) == [10, 11, 13]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "call",
    [
        None,
        "Tile::pair(data)",
        "t.pair(data)",
        "Tile::forward(data)",
        "t.keep(data[0]); auto p = &Tile::pair",
    ],
)
def test_a_library_or_a_use_still_checks_the_helper(tmp_path, suffix, call):
    source = HEADER
    if call is not None:
        source += KERNEL.replace("t.keep(data[0])", call)
    path = tmp_path / f"unit{suffix}"
    path.write_text(source)
    with pytest.raises(ReferenceParameterError, match="argument 1 of 'step'"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
