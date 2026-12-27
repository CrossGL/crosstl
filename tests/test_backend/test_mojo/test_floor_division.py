"""Mojo's ``//`` and ``%`` round the quotient down, which CrossGL's integer operators do not.

The forms were run on GLSL, HLSL and SPIR-V and compared with Mojo for negative, zero and extreme dividends.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused

_SOURCE = """from max.gpu import global_idx, thread_idx, lane_id

def helper(k: Int32) -> Int32:
    return k - 9

def bump(mut k: Int32):
    k -= 9

def probe(iin: UnsafePointer[Int32, MutAnyOrigin], fin: UnsafePointer[Float32, MutAnyOrigin], outp: UnsafePointer[Int32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var a: Int32 = iin[i]
    var b: Int32 = iin[i + 1]
    var u: UInt32 = UInt32(a)
    var x: Float32 = fin[i]
    var v = SIMD[DType.int32, 2](a, b)
"""


def _import(tmp_path, body):
    path = tmp_path / "kernel.mojo"
    path.write_text(_SOURCE + "".join(f"    {line}\n" for line in body.splitlines()))
    return crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("a // 3", "((a / 3) - (((a % 3) < 0) ? 1 : 0))"),
        ("a % 3", "((a % 3) + (((a % 3) < 0) ? 3 : 0))"),
        ("a // b", "((a / b) - ((((a % b) != 0) && ((a < 0) != (b < 0))) ? 1 : 0))"),
        ("a % b", "((a % b) + ((((a % b) != 0) && ((a < 0) != (b < 0))) ? b : 0))"),
        ("a // 8", "(a >> 3)"),
        ("a % 8", "(a & 7)"),
        ("helper(a) // 4", "(helper(a) >> 2)"),
        ("v // 4", "(v >> 2)"),
        ("v // v", "((v / v) + (((v % v) * sign(v)) >> 31))"),
        ("v // 3", "((v / ivec2(3)) + ((v % ivec2(3)) >> 31))"),
        ("v % 3", "((v % ivec2(3)) + (ivec2(3) & ((v % ivec2(3)) >> 31)))"),
        ("x // 2.0", "floor(x / 2.0)"),
        ("x % 2.0", "(x - (2.0 * floor(x / 2.0)))"),
        ("Int32((thread_idx.x - 1) // 2)", "(int((gl_LocalInvocationID.x - 1)) >> 1)"),
    ],
)
def test_operands_that_may_be_negative_round_down(tmp_path, source, crossgl):
    assert crossgl in _import(tmp_path, f"var r = {source}\noutp[i] = 0")


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("i // 3", "(i / 3)"),
        ("(i + 1) % 3", "((i + 1) % 3)"),
        ("Int(i) % 3", "(int(i) % 3)"),
        ("u // 3", "(u / 3)"),
        ("(a & 7) // 3", "((a & 7) / 3)"),
        ("lane_id() % 3", "(WaveGetLaneIndex() % 3)"),
        ("global_idx.y // 3", "(gl_GlobalInvocationID.y / 3)"),
    ],
)
def test_operands_that_are_never_negative_keep_the_operator(tmp_path, source, crossgl):
    assert crossgl in _import(tmp_path, f"var r = {source}\noutp[i] = 0")


def test_a_local_is_judged_by_every_value_it_gets(tmp_path):
    imported = _import(
        tmp_path,
        "var up = 0\nvar down = 0\nvar given: Int32 = 1\n"
        "for k in range(4):\n    up += k // 3\n"
        "for n in range(-4, 4):\n    down += n // 3\n"
        "bump(given)\noutp[i] = Int32(up // 5) + Int32(down // 5) + given // 5",
    )
    assert "(k / 3)" in imported
    assert "((n / 3) - (((n % 3) < 0) ? 1 : 0))" in imported
    assert "int((up / 5))" in imported
    assert "((down / 5) - (((down % 5) < 0) ? 1 : 0))" in imported
    assert "((given / 5) - (((given % 5) < 0) ? 1 : 0))" in imported


def test_compound_assignment_rounds_down(tmp_path):
    imported = _import(tmp_path, "a //= 3\na %= 8\nu //= 3\noutp[i] = a")
    assert "a = ((a / 3) - (((a % 3) < 0) ? 1 : 0));" in imported
    assert "a = (a & 7);" in imported
    assert "u /= 3;" in imported


@pytest.mark.parametrize(
    "body",
    ["outp[i] = helper(a) // 3", "outp[helper(a)] //= 3"],
)
def test_an_operand_that_calls_a_function_is_not_written_twice(tmp_path, body):
    with pytest.raises(
        MojoImportRefused, match="calls a function|function call selects"
    ):
        _import(tmp_path, body)
