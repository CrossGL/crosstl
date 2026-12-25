"""Vectors read from buffers of 8- and 16-bit scalars, and arguments that are only there for some pipelines."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

WIDE = ("vulkan", "opengl", "wgsl")
ROWS = """
#include <metal_stdlib>
using namespace metal;
template <typename T>
float row_product(const device T* rows, const device T* column, device T* copies, int length, int row) {
    const device vec<T, 4>* row4 = (const device vec<T, 4>*)(rows + row * length);
    const device vec<T, 4>* column4 = (const device vec<T, 4>*)column;
    float total = 0;
    for (int i = 0; i < length / 4; i++) { total += dot(float4(row4[i]), float4(column4[i])); }
    ((device vec<T, 4>*)copies)[row] = row4[1];
    return total;
}
kernel void products(const device ELEMENT* rows [[buffer(0)]], const device ELEMENT* column [[buffer(1)]],
                     device ELEMENT* copies [[buffer(2)]], device float* sums [[buffer(3)]],
                     const device int* starts [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]]) {
    rows += starts[0];
    column += starts[1];
    sums[group.x] = row_product(rows, column, copies, 8, int(group.x));
}
"""


@pytest.mark.parametrize("element", ["half", "ushort", "uchar"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_vectors_in_buffers_of_their_own_scalars(tmp_path, target, element):
    """The buffers keep the layout that they have in a program without the vectors."""
    narrow = {"half": "e", "ushort": "H", "uchar": "B"}[element]
    if target in WIDE or target == "directx" and element == "uchar":
        narrow = "f" if element == "half" else "I"
    rows = [i % 13 for i in range(26)]
    column = [9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8]
    buffers = [
        (narrow, rows),
        (narrow, column),
        (narrow, [0] * 12),
        ("f", [0.0] * 3),
        ("i", [2, 4]),
    ]
    source = ROWS.replace("ELEMENT", element)
    _r, _c, copies, sums, _s = kernel_values(
        tmp_path, source, target, buffers, 3, dx_layout=True
    )
    taken = [rows[2 + 8 * row : 10 + 8 * row] for row in range(3)]
    assert sums == [sum(a * b for a, b in zip(row, column[4:])) for row in taken]
    assert copies == [value for row in taken for value in row[4:]]


OPTIONAL = """
#include <metal_stdlib>
using namespace metal;
constant bool with_bias [[function_constant(2)]];
struct Sum {
    static float at(const device half* values, const device half* bias, float scale,
                    uint i [[thread_position_in_grid]]) {
        half4 four = ((const device half4*)values)[i];
        float total = dot(float4(four), float4(1.0f));
        return with_bias ? total + scale * bias[i] : total;
    }
};
kernel void sums(const device half* values [[buffer(0)]],
                 const device half* bias [[buffer(1), function_constant(with_bias)]],
                 device float* out [[buffer(2)]],
                 constant float& scale [[buffer(3), function_constant(with_bias)]],
                 constant int& start [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    values += start;
    out[i] = Sum::at(values, bias, scale, i);
}
"""


@pytest.mark.parametrize(
    "target",
    "directx opengl vulkan wgsl slang rust cuda hip opencl mojo metal".split(),
)
def test_arguments_that_a_function_constant_leaves_out(tmp_path, target):
    """Only Metal binds them on a condition; the other targets declare the resource in every pipeline."""
    path = tmp_path / "sums.metal"
    path.write_text(OPTIONAL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert ("function_constant(with_bias)" in code) == (target == "metal")
    if target in ("directx", "opengl"):
        return  # The host defines the constant before it compiles these.
    from tools.coverage import validators

    language = "spirv" if target == "vulkan" else target
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log[:500]


UNREAD = """
#include <metal_stdlib>
using namespace metal;
template <typename T, bool batched>
[[kernel]] void pair(const device T* values, device T* out, const constant int& stride,
                     const constant int* shape, const constant int64_t* strides,
                     uint3 at [[thread_position_in_grid]]) {
    if (batched) {
        values += at.z % shape[0] * strides[0];
    }
    const device vec<T, 4>* rows = (const device vec<T, 4>*)(values + at.x * stride);
    out[at.x] = dot(rows[0], rows[1]);
}
template [[host_name("whole")]] [[kernel]] decltype(pair<half, false>) pair<half, false>;
template [[host_name("batch")]] [[kernel]] decltype(pair<half, true>) pair<half, true>;
"""


@pytest.mark.parametrize(
    "target", "directx opengl vulkan wgsl slang cuda hip opencl metal".split()
)
def test_a_selected_kernel_keeps_the_buffers_it_does_not_read(tmp_path, target):
    """The host binds them whether the pointers of the kernel were moved to the module or not."""
    path = tmp_path / "pair.metal"
    path.write_text(UNREAD)
    code = crosstl.translate(
        str(path), backend=target, format_output=False, entry_point="whole"
    )
    for name in ("shape", "strides"):
        assert re.search(rf"\b{name}\b", code), name
