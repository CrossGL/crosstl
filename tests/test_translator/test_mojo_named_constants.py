"""Mojo element types and sizes that ``alias`` and ``comptime`` declarations name, read and written."""

import pytest

import crosstl
from tools.coverage import validators

HEAT = """
from gpu import thread_idx
from layout import Layout, LayoutTensor
alias dtype = DType.float32
alias WIDTH = 8
alias HEIGHT = 4
alias grid = Layout.row_major(HEIGHT, WIDTH)
fn clamped[limit: Int](i: Int) -> Int:
    return max(0, min(limit - 1, i))
fn heat(src: LayoutTensor[dtype, grid, MutAnyOrigin], dst: LayoutTensor[dtype, grid, MutAnyOrigin]):
    var col = Int(thread_idx.x)
    dst[1, col] = src[clamped[HEIGHT](col + 1), clamped[WIDTH](col - 1)][0]
"""


def _translated(tmp_path, target):
    path = tmp_path / "k.mojo"
    path.write_text(HEAT)
    return crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize(
    "target", ("metal", "directx", "vulkan", "opengl", "wgsl", "slang", "rust", "cuda")
)
def test_a_tensor_takes_a_named_element_type(tmp_path, target):
    assert _translated(tmp_path, target)


def test_mojo_output_gives_untyped_constants_the_type_of_the_other_operand(tmp_path):
    code = _translated(tmp_path, "mojo")
    assert "min(Int32((HEIGHT - 1)), i)" in code
    if not validators.missing("mojo"):
        result = validators.validate("mojo", code, "compute")
        assert result.accepted, result.log
