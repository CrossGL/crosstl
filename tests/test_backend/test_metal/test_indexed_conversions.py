"""An indexed Metal pointer is an lvalue in the pointee's address space."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor, MetalStructMethodError
from tests.kernel_value_helpers import kernel_values

MASK = """
struct Mask {
    int bit;
    operator bool() thread { return false; }
    operator bool() const threadgroup { return bit != 0; }
    operator bool() const device { return bit > 0; }
    operator bool() const constant { return true; }
};
typedef struct Mask mask_t;
"""


@pytest.mark.parametrize(
    "pointer,qualifiers",
    [
        ("const device mask_t*", "const_device"),
        ("const constant mask_t*", "const_constant"),
        ("const threadgroup Mask*", "const_threadgroup"),
        ("thread Mask* const", "mutable_thread"),
    ],
)
def test_indexed_pointer_selects_the_element_conversion(pointer, qualifiers):
    source = MASK + f"""
    bool read({pointer} mask, uint i, uint step) {{
        return bool(mask[i + 2 * step]);
    }}
    """
    result = MetalPreprocessor().preprocess(source)
    helper = f"Mask__operator_bool__metal_receiver_{qualifiers}_unqualified"
    assert f"return {helper}(mask[i + 2 * step]);" in result


def test_indexed_device_mask_in_a_kernel_with_buffer_attributes():
    source = MASK + """
    kernel void masked(const device mask_t* mask [[buffer(11)]],
                       device int* out [[buffer(12)]],
                       uint i [[thread_position_in_grid]]) {
        out[i] = bool(mask[i + 1]) ? 1 : 0;
    }
    """
    result = MetalPreprocessor().preprocess(source)
    helper = "Mask__operator_bool__metal_receiver_const_device_unqualified"
    assert f"{helper}(mask[i + 1])" in result


def test_indexing_does_not_make_the_element_writable():
    source = MASK + """
    bool read(const thread Mask* mask, uint i) {
        return bool(mask[i]);
    }
    """
    with pytest.raises(MetalStructMethodError) as error:
        MetalPreprocessor().preprocess(source)
    assert error.value.reason == "conversion-operator-no-viable"
    assert "const thread Mask" in error.value.receiver_type


@pytest.mark.parametrize("target", ["directx", "vulkan", "opengl", "slang"])
def test_only_the_selected_mask_element_controls_the_write(tmp_path, target):
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + MASK + """
    kernel void masked(const device mask_t* mask [[buffer(0)]],
                       device int* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
        out[i] = bool(mask[i + 1]) ? 7 : -3;
    }
    """
    inputs = [777, -4, 0, 1, 2, -10, -777]
    values = kernel_values(tmp_path, source, target, [("i", inputs), ("i", [3] * 7)], 5)
    assert values == [inputs, [-3, -3, 7, 7, -3, 3, 3]]
