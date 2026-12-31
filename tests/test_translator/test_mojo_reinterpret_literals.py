"""Bit reinterpretation must use the source type when the literal could also fill a vector."""

import subprocess

import pytest

import crosstl
from tools.coverage import validators

SCALARS_AND_VECTORS = """shader Bits {
    uint all_ones() { return asuint(-1); }
    uint sign_bit() { return asuint(-2147483647 - 1); }
    uint float_bits() { return asuint(-1.0); }
    uint signed_zero() { return floatBitsToUint(-0.0); }
    int high_bit() { return asint(0x80000000u); }
    int negative_one() { return asint(0xffffffffu); }
    float from_bits() { return asfloat(0xbf800000u); }
    uvec2 pack_signed(ivec2 x) { return asuint(x); }
    uvec2 pack_floats(vec2 x) { return asuint(x); }
    ivec2 unpack_signed(uvec2 x) { return asint(x); }
    vec2 unpack_floats(uvec2 x) { return asfloat(x); }
}"""


def translate(tmp_path, source, extension="cgl"):
    path = tmp_path / f"literal.{extension}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="mojo", format_output=False)


def test_reinterpret_literals_keep_their_source_type(tmp_path):
    output = translate(tmp_path, SCALARS_AND_VECTORS)
    assert "asuint(Int32((-1)))" in output
    assert "asuint(Int32(((-2147483647) - 1)))" in output
    assert "asuint(Float32((-1.0)))" in output
    assert "asuint(Float32((-0.0)))" in output
    assert "asint(UInt32(2147483648))" in output
    assert "asint(UInt32(4294967295))" in output
    assert "asfloat(UInt32(3212836864))" in output
    assert output.count("return asuint(x)") == 2
    assert "return asint(x)" in output
    assert "return asfloat(x)" in output


@pytest.mark.parametrize(
    "extension,source",
    [
        (
            "hlsl",
            "int2 neg(int2 x) { return -x; }\nint flip(int k) { return -1 - k; }",
        ),
        (
            "wgsl",
            "fn neg(x: vec2<i32>) -> vec2<i32> { return -x; }\n"
            "fn flip(k: i32) -> i32 { return -1 - k; }",
        ),
    ],
    ids=["hlsl", "wgsl"],
)
def test_wrapping_arithmetic_uses_both_overloads(tmp_path, extension, source):
    output = translate(tmp_path, source, extension)
    assert "def asuint(value: SIMD[DType.int32, 2])" in output
    assert "def asuint(value: Int32)" in output
    assert "asuint(Int32((-1)))" in output
    assert "asuint(x)" in output
    assert "asuint(k)" in output


def test_reinterpret_overloads_keep_all_bits_on_mojo(tmp_path):
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo compiler not installed")
    output = translate(tmp_path, SCALARS_AND_VECTORS)
    path = tmp_path / "bits.mojo"
    path.write_text(output + """
def main():
    print(all_ones(), sign_bit(), float_bits(), signed_zero())
    print(high_bit(), negative_one(), from_bits())
    var packed = pack_signed(SIMD[DType.int32, 2](-2147483648, -1))
    print(packed[0], packed[1])
    var signed_values = unpack_signed(packed)
    print(signed_values[0], signed_values[1])
    var fp = pack_floats(SIMD[DType.float32, 2](-1.0, 1.0))
    print(fp[0], fp[1])
    var decoded = unpack_floats(fp)
    print(decoded[0], decoded[1])
""")
    result = subprocess.run(
        [*mojo, "run", str(path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "4294967295 2147483648 3212836864 2147483648",
        "-2147483648 -1 -1.0",
        "2147483648 4294967295",
        "-2147483648 -1",
        "3212836864 1065353216",
        "-1.0 1.0",
    ]
