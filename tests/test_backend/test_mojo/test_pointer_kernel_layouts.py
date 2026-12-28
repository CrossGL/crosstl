"""A three-lane SIMD field in a Mojo kernel argument occupies three words."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

_KERNEL = """from max.gpu import global_idx

@fieldwise_init
struct Params(TrivialRegisterPassable):
    var a: SIMD[DType.float32, 3]
    var b: Float32

def probe(outp: UnsafePointer[Float32, MutAnyOrigin], params: Params):
    var i: Int = global_idx.x
    outp[i] = params.a[0] + params.a[1] * params.a[2] - params.b
"""


@pytest.mark.parametrize(("width", "offset"), [(3, 12), (4, 16)])
def test_scalar_follows_simd_field(tmp_path, width, offset):
    path = tmp_path / "kernel.mojo"
    path.write_text(_KERNEL.replace("float32, 3", f"float32, {width}"))
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert re.search(rf"OpMemberDecorate %\S+ 1 Offset {offset}\b", code)


def test_packed_argument_survives_crossgl_round_trip(tmp_path):
    path = tmp_path / "kernel.mojo"
    path.write_text(_KERNEL)
    crossgl = path.with_suffix(".cgl")
    crossgl.write_text(crosstl.translate(str(path), backend="cgl", format_output=False))
    code = crosstl.translate(str(crossgl), backend="directx", format_output=False)
    assert re.search(r"params\.b = asfloat\(\w+\[0\]\.w\);", code)


@pytest.mark.parametrize("target", ["directx", "vulkan"])
def test_kernel_reads_fourth_word(tmp_path, target):
    # Pad to two registers so an incorrect read at byte 16 is still in bounds.
    stored = kernel_values(
        tmp_path,
        _KERNEL,
        target,
        [("f", [0]), ("f", [2, 3, 4, 5, 0, 0, 0, 0])],
        1,
        suffix=".mojo",
    )
    assert list(stored[0]) == [9.0]
