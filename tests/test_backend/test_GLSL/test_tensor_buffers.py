"""GL_ARM_tensors through the dense shaped buffer interface."""

import struct

import pytest

import crosstl
from crosstl.backend.GLSL.unsupported_types import GLSLTypeUnsupportedError
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_byte_address_buffers import _run_metal

KERNEL = """#version 460
#extension GL_ARM_tensors : require
layout(local_size_x=1) in;
layout(set=0,binding=0) readonly uniform tensorARM<float,4> sourceTensor;
layout(set=0,binding=1) writeonly uniform tensorARM<float,4> sinkTensor;
void moveData() {
    uint cgl_tensor_offset = tensorSizeARM(sourceTensor,2) - 2u;
    uint src[4] = uint[](1, 2, cgl_tensor_offset, 1);
    uint dst[4] = uint[](0, 1, 2, 2);
    float data[3];
    tensorReadARM(sourceTensor,src,data);
    tensorWriteARM(sinkTensor,dst,data);
}
void main() { moveData(); }
"""


def _translate(tmp_path, target, source=KERNEL, **kwargs):
    path = tmp_path / "move.comp"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False, **kwargs)


def _case():
    # [1,2,3,1] in a 2x3x5x7 tensor starts at element 197.
    # [0,1,2,2] in a 1x3x7x9 tensor starts at element 83.
    payload = [0x80000000, 0x3F012345, 0x7FC00123]
    src = [2, 3, 5, 7] + list(range(210)) + [0x01234567] * 7
    src[4 + 197 : 4 + 200] = payload
    dst = [1, 3, 7, 9] + [0xADC05E12] * (189 + 9)
    want = dst.copy()
    want[4 + 83 : 4 + 86] = payload
    return src, dst, want


def test_shape_and_element_buffer_occupy_a_single_binding(tmp_path):
    result = _translate(tmp_path, "metal")
    assert "const device uint* sourceTensor [[buffer(0)]]" in result
    assert "device uint* sinkTensor [[buffer(1)]]" in result
    assert result.count("[[buffer(") == 2
    assert "tensorARM" not in result and "tensorReadARM" not in result
    assert "sourceTensor[2]" in result
    assert "as_type<float>" in result and "as_type<uint>" in result


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_read_and_write_dense_tensor_on_vulkan(tmp_path, target):
    src, dst, want = _case()
    actual = kernel_values(
        tmp_path, KERNEL, target, [("I", src), ("I", dst)], 1, suffix=".comp"
    )
    assert actual == [src, want]


def test_read_and_write_dense_tensor_on_metal(tmp_path):
    def pack(words):
        return struct.pack(f"<{len(words)}I", *words)

    src, dst, want = _case()
    code = _translate(tmp_path, "metal")
    buffers = {"sourceTensor": pack(src), "sinkTensor": pack(dst)}
    assert _run_metal(code, buffers) == {**buffers, "sinkTensor": pack(want)}


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("element", ["float", "uint", "int"])
def test_array_width_and_signed_words(tmp_path, width, element):
    source = KERNEL.replace("float", element).replace("data[3]", f"data[{width}]")
    src, dst, _ = _case()
    want = dst.copy()
    want[87 : 87 + width] = src[201 : 201 + width]
    actual = kernel_values(
        tmp_path, source, "vulkan", [("I", src), ("I", dst)], 1, suffix=".comp"
    )
    assert actual == [src, want]


def test_scalar_copy(tmp_path):
    src, dst, _ = _case()
    want = dst.copy()
    want[87] = src[201]
    source = KERNEL.replace("float data[3]", "float data")
    actual = kernel_values(
        tmp_path, source, "vulkan", [("I", src), ("I", dst)], 1, suffix=".comp"
    )
    assert actual == [src, want]


@pytest.mark.parametrize(
    "before,after",
    [
        ("readonly uniform", "writeonly uniform"),
        ("readonly uniform", "readonly writeonly uniform"),
        ("sourceTensor,2", "sourceTensor,4"),
        ("float,4", "float,9"),
        ("float,4", "float,4294967295"),
        ("float data[3]", "const float data[3]"),
        ("tensorReadARM", "float x = tensorReadARM"),
        ("uint src[4]", "uint src[4][1]"),
        ("sourceTensor;", "sourceTensor[2];"),
        ("writeonly uniform", "readonly uniform"),
        ("float,4", "double,4"),
        ("uint src[4]", "uint src[2]"),
        ("float data[3]", "int data[3]"),
        ("float data[3]", "float data[3][1]"),
        ("src,data);", "src,data,gl_TensorOperandsOutOfBoundsValueARM,0.0);"),
        ("tensorReadARM", "processTensor"),
        ("void moveData() {", "void moveData() { uint sourceTensor=0u;"),
        ("sourceTensor,src", "sourceTensor,makeCoords()"),
    ],
)
def test_reject_unrepresented_transfers(tmp_path, before, after):
    assert before in KERNEL
    with pytest.raises(GLSLTypeUnsupportedError, match="tensorARM"):
        _translate(tmp_path, "metal", KERNEL.replace(before, after))


@pytest.mark.parametrize("target", ["cgl", "opengl"])
def test_buffer_shader_no_longer_requires_tensor_extension(tmp_path, target):
    code = _translate(tmp_path, target)
    assert "GL_ARM_tensors" not in code
    assert "sourceTensor" in code and "sinkTensor" in code


def test_dynamic_dimension_query_and_separate_scopes(tmp_path):
    source = KERNEL.replace(
        "uint cgl_tensor_offset = tensorSizeARM(sourceTensor,2) - 2u;",
        "uint d = tensorSizeARM(sourceTensor,0);"
        "uint cgl_tensor_offset = tensorSizeARM(sourceTensor,d) - 2u;",
    ).replace(
        "tensorReadARM(sourceTensor,src,data);",
        "if (d == 2u) { tensorReadARM(sourceTensor,src,data); } else { return; }",
    )
    src, dst, want = _case()
    actual = kernel_values(
        tmp_path, source, "vulkan", [("I", src), ("I", dst)], 1, suffix=".comp"
    )
    assert actual == [src, want]


def test_host_can_require_opaque_tensor_diagnostic(tmp_path):
    with pytest.raises(GLSLTypeUnsupportedError, match="tensorARM"):
        _translate(tmp_path, "metal", source_options={"tensor_buffers": False})


def test_rank_one_and_aliased_coordinates_are_evaluated_once(tmp_path):
    source = """#version 460
#extension GL_ARM_tensors : require
layout(local_size_x=1) in;
layout(binding=0) uniform tensorARM<uint,1> t;
void main() {
    uint pos[1] = uint[](2);
    uint out_pos[1] = uint[](0);
    tensorReadARM(t, pos, pos);
    tensorWriteARM(t, out_pos, pos);
}
"""
    buf = [4, 7, 9, 2**32 - 1, 13, 41]
    result = kernel_values(tmp_path, source, "vulkan", [("I", buf)], 1, suffix=".comp")
    assert result == [[4, 2**32 - 1, 9, 2**32 - 1, 13, 41]]
