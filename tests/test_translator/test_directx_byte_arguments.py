"""Byte roots keep their widened HLSL storage through helper calls."""

import pytest

from crosstl import translate
from crosstl.translator.codegen.directx_codegen import (
    DirectXResourcePointerParameterError,
    HLSLCodeGen,
)
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.kernel_value_helpers import run_code


def _translate(tmp_path, scalar, layout):
    path = tmp_path / "bytes.cu"
    path.write_text("""
__device__ int pick(const T *src, unsigned i) { return src[i]; }
__device__ void store(T *dst, unsigned i, int n) { dst[i] = n; }
__device__ int forward(const T *src, unsigned i) { return pick(src + 1, i); }
extern "C" __global__ void test(const T *src, T *dst, int *values) {
    unsigned lane = threadIdx.x;
    int n = forward(src, lane++);
    values[lane - 1] = n;
    store(dst + 1, lane - 1, n + 129);
}
""".replace("T", scalar))
    return translate(
        str(path),
        backend="directx",
        format_output=False,
        source_options={"threadgroup_size": [4, 1, 1]},
        narrow_buffer_layout=layout,
    )


@pytest.mark.parametrize(
    "scalar,carrier", [("unsigned char", "uint"), ("signed char", "int")]
)
def test_byte_helpers_keep_resource_parameters(tmp_path, scalar, carrier):
    code = _translate(tmp_path, scalar, "widened")
    # A layout mismatch used to regenerate the module with global buffers.
    assert f"int pick(StructuredBuffer<{carrier}> src," in code
    assert f"void store(RWStructuredBuffer<{carrier}> dst," in code
    assert "return src[uint((src_offset + i))];" in code
    assert code.count("lane++") == 1


@pytest.mark.parametrize("layout", ["widened", "source"])
@pytest.mark.parametrize(
    "scalar,values,stored",
    [
        ("unsigned char", [0, 127, 128, 255], [129, 0, 1, 128]),
        ("signed char", [0, 127, -128, -1], [-127, 0, 1, -128]),
    ],
)
def test_byte_helpers_preserve_offsets_and_guard_elements(
    tmp_path, layout, scalar, values, stored
):
    def words(data):
        if layout == "widened":
            return [value & 0xFFFFFFFF for value in data]
        packed = bytes(value & 255 for value in data)
        return [int.from_bytes(packed[i : i + 4], "little") for i in (0, 4)]

    code = _translate(tmp_path, scalar, layout)
    src = words([12, *values, 13, 14, 15])
    dst = words(list(range(33, 41)))
    actual = run_code(
        tmp_path, "hlsl", code, [("I", src), ("I", dst), ("i", [-1] * 4)], 1
    )
    assert actual == [src, words([33, *stored, 38, 39, 40]), values]


@pytest.mark.parametrize(
    "resource,reason",
    [
        ("StructuredBuffer<u8>", "access-mismatch"),
        ("RWStructuredBuffer<i8>", "element-type-mismatch"),
        ("RWStructuredBuffer<uint>", "element-type-mismatch"),
    ],
)
def test_matching_carriers_do_not_override_the_source_contract(resource, reason):
    source = f"""
    shader ByteRoot {{
        compute {{
            void store_at(device u8* bytes) {{ bytes[0] = 1; }}
            void main({resource} root @binding(0)) {{ store_at(&root[2]); }}
        }}
    }}
    """
    with pytest.raises(DirectXResourcePointerParameterError) as caught:
        HLSLCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())
    assert caught.value.reason == reason
