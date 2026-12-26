"""The constants of Mojo's ``math`` module, under each spelling an import gives them."""

import pytest

import crosstl

BODY = """
fn kernel(o: UnsafePointer[Float32]):
    o[0] = Float32({spelling}) * o[1]

fn main() raises:
    var ctx = DeviceContext()
    ctx.enqueue_function[kernel](grid_dim=1, block_dim=1)
"""


@pytest.mark.parametrize(
    "line, spelling, value",
    [
        ("from math import pi", "pi", "3.14159"),
        ("from std.math import sin, tau as turn", "turn", "6.28318"),
        ("import math", "math.e", "2.71828"),
        ("from std import math", "math.pi", "3.14159"),
        ("from math.constants import log2e", "log2e", "1.44269"),
    ],
)
def test_imported_constants_have_values(tmp_path, line, spelling, value):
    path = tmp_path / "k.mojo"
    path.write_text(
        f"from gpu.host import DeviceContext\n{line}\n{BODY.format(spelling=spelling)}"
    )
    assert value in crosstl.translate(str(path), backend="wgsl")


def test_a_variable_named_like_a_constant_stays(tmp_path):
    path = tmp_path / "k.mojo"
    path.write_text(
        "from gpu.host import DeviceContext\nfrom math import pi\n"
        + BODY.format(spelling="e").replace("    o[0]", "    var e = o[2]\n    o[0]")
    )
    assert "2.718" not in crosstl.translate(str(path), backend="wgsl")
