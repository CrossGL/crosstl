"""Validate type selection, refusal diagnostics and code sharing for bitfield operations."""

import pytest

from crosstl.translator.codegen.opencl_extended_bits import lower_bit_call
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from crosstl.translator.codegen.opencl_types import INT

from .opencl_check import translate


def _shader(body):
    return "shader Bits { compute { buffer int* outp; void main() { " + body + " } } }"


@pytest.mark.parametrize(
    "base,signed,unsigned,src,dst",
    [
        ("i8", "i8", "u8", "char", "uchar"),
        ("u16vec3", "i16vec3", "u16vec3", "short3", "ushort3"),
        ("ivec2", "ivec2", "uvec2", "int2", "uint2"),
        ("u64vec4", "i64vec4", "u64vec4", "long4", "ulong4"),
    ],
)
def test_extended_bit_types_and_crossgl_equivalents(
    tmp_path, base, signed, unsigned, src, dst
):
    shader = _shader(f"""
        {base} x;
        {base} a = bit_reverse(x);
        {signed} b = bitfield_extract_signed(x, 1u, 3u);
        {unsigned} c = bitfield_extract_unsigned(x, 2u, 0u);
        {base} d = bitfield_insert(x, a, 0u, 4u);
        {base} e = bitfieldReverse(x);
        {base} f = bitfieldExtract(x, 1, 3);
        {base} g = bitfieldInsert(x, a, 0, 4);
    """)
    code = translate(tmp_path, shader, "bits.cgl")
    assert code.count("static inline ") == 4
    assert f"{src} b = cgl_bitfield_extract_signed_" in code
    assert f"{dst} c = cgl_bitfield_extract_unsigned_" in code
    assert (
        f"f = cgl_bitfield_extract_{'signed' if base == signed else 'unsigned'}_"
        in code
    )


def test_offsets_and_counts_are_evaluated_once(tmp_path):
    code = translate(
        tmp_path,
        _shader("""
        int i = 0;
        int n = 1;
        outp[0] = bitfield_extract_signed(1u, i++, n++);
    """),
        "once.cgl",
    )
    assert code.count("i++") == code.count("n++") == 1


def test_native_integer_functions_round_trip(tmp_path):
    code = translate(
        tmp_path,
        """
        kernel void bits(global int* data, global uint* u) {
            data[0] = bitfield_extract_signed(u[1], 1u, 7u);
            u[0] = bitfield_extract_unsigned(data[1], 0u, 16u);
            data[2] = bitfield_insert(data[1], bit_reverse(data[3]), 2u, 4u);
        }
    """,
        "bits.cl",
    )
    for name in (
        "bit_reverse",
        "bitfield_extract_signed",
        "bitfield_extract_unsigned",
        "bitfield_insert",
    ):
        assert f"return {name}(" in code


@pytest.mark.parametrize(
    "call",
    [
        "bit_reverse(1.0)",
        "bit_reverse(1, 2)",
        "bitfield_insert(1, 2u, 3u, 0u)",
        "bitfield_extract_unsigned(1, ivec2(0), 2)",
        "bitfield_extract_signed(1, 0, 0.5)",
        "bitfield_extract_signed(1, 0)",
    ],
)
def test_invalid_bitfield_operands_are_refused(tmp_path, call):
    with pytest.raises(OpenCLLoweringRefused, match=call.split("(")[0]):
        translate(tmp_path, _shader(f"outp[0] = {call};"), "bad.cgl")


def test_unrecognized_bit_operation_is_never_passed_to_opencl():
    with pytest.raises(
        OpenCLLoweringRefused, match="unknown OpenCL bit operation 'bit_rotate'"
    ):
        lower_bit_call(None, "bit_rotate", ["x"], [INT])
