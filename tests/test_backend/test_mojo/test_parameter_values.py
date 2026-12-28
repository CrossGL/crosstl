"""Mojo functions with compile-time values as parameters (Mojo manual, "Parameterization")."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = """from gpu import global_idx
from memory import UnsafePointer
alias dtype = DType.float32
alias N = 3
"""
KERNEL = HEADER + """
fn scale[n: Int, eps: Float32 = 0.5](x: Float32) -> Float32:
    var a = InlineArray[Float32, n](fill=x)
    var s: Scalar[dtype] = 0
    for i in range(n):
        s += a[i] * eps
    return s

fn outer[k: Int](x: Float32) -> Float32:
    return scale[k + 1](x) + scale[n=k, eps=2.0](x)

fn power[n: Int](x: Float32) -> Float32:
    @parameter
    if n == 0:
        return 1
    else:
        return x * power[n - 1](x)

fn square(x: Float32) -> Float32:
    return x * x

fn twice[f: fn (Float32) -> Float32](x: Float32) -> Float32:
    return f(f(x))

fn softened[eps: Float32 = 0.25](x: Float32) -> Float32:
    return x + eps

fn k(o: UnsafePointer[Scalar[dtype]]):
    var i = Int(global_idx.x)
    o[i] = scale[2](1.0)
    o[i + 1] = outer[N](1.0)
    o[i + 2] = power[4](2.0)
    o[i + 3] = twice[square](3.0)
    o[i + 4] = softened(1.0) + softened[1.0](1.0)
    o[i + 5] = o[i + 2] ** 2
"""


def _translate(tmp_path, source, backend="cgl"):
    path = tmp_path / "kernel.mojo"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_each_call_uses_its_values(tmp_path, target):
    ((*values,),) = kernel_values(
        tmp_path, KERNEL, target, [("f", [0.0] * 6)], 1, suffix=".mojo"
    )
    assert values == [1.0, 8.0, 16.0, 81.0, 3.25, 256.0]


def test_a_function_is_written_once_for_equal_values(tmp_path):
    code = _translate(
        tmp_path,
        HEADER
        + "fn f[n: Int = 2](x: Float32) -> Float32:\n    return x * n\n"
        + "fn k(o: UnsafePointer[Float32]):\n    var i = Int(global_idx.x)\n"
        + "    o[i] = f(1.0) + f[2](1.0) + f[1 + 1](1.0) + f[3](1.0)\n",
    )
    assert code.count("float f(float x)") == 1
    assert code.count("float f_3(float x)") == 1
    assert "f_2" not in code


def test_an_unused_function_without_values_is_left_out(tmp_path):
    code = _translate(
        tmp_path,
        HEADER
        + "fn f[n: Int](x: Float32) -> Float32:\n    return x * n\n"
        + "fn k(o: UnsafePointer[Float32]):\n    o[Int(global_idx.x)] = 1.0\n",
    )
    assert "* n" not in code


def test_endless_instances_are_refused(tmp_path):
    source = (
        HEADER
        + "fn f[n: Int](x: Float32) -> Float32:\n    return f[n + 1](x)\n"
        + "fn k(o: UnsafePointer[Float32]):\n    o[Int(global_idx.x)] = f[0](1.0)\n"
    )
    with pytest.raises(ValueError, match="take more than 512 values"):
        _translate(tmp_path, source)
