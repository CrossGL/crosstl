"""Selecting a storage pointer overload before and after binding its resource."""

import pytest

import crosstl
from crosstl.translator.codegen.opengl_values import OpenGLMappedOverloadError
from tests.kernel_value_helpers import kernel_values

INTEGER = """int sampleAt(int i, constant int* items) {
    return items[i];
}"""
UNSIGNED = """int sampleAt(int i, constant uint* items) {
    return int(items[i]) + 1000;
}"""
FLOAT = """int sampleAt(float coordinate, constant int* items) {
    return sampleAt(int(coordinate) + 1, items) + 100;
}"""


def shader(buffer, helpers):
    return f"""shader Samples {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main({buffer} values @buffer(0), RWStructuredBuffer<int> result @buffer(1)) {{
                result[0] = sampleAt(1, values);
                result[1] = sampleAt(1.5, values);
            }}
        }}
    }}"""


@pytest.mark.parametrize("buffer", ["StructuredBuffer<int>", "RWStructuredBuffer<int>"])
@pytest.mark.parametrize("reverse", [False, True])
def test_overload_for_a_whole_buffer_and_its_forwarded_pointer(
    tmp_path, buffer, reverse
):
    helpers = [INTEGER, FLOAT, UNSIGNED]
    if reverse:
        helpers.reverse()
    source = shader(buffer, "\n".join(helpers))
    buffers = [("i", [2, 8, 13]), ("i", [-1, -1, -1])]
    values = kernel_values(tmp_path, source, "opengl", buffers, 1, suffix=".cgl")
    assert list(values[0]) == [2, 8, 13]
    assert list(values[1]) == [8, 113, -1]


def test_no_element_conversion_for_a_storage_pointer(tmp_path):
    path = tmp_path / "bad.cgl"
    path.write_text(shader("StructuredBuffer<uint>", INTEGER + "\n" + FLOAT))
    with pytest.raises(OpenGLMappedOverloadError, match="sampleAt"):
        crosstl.translate(str(path), backend="opengl", format_output=False)


def test_a_declared_buffer_parameter_still_wins(tmp_path):
    direct = """int sampleAt(int i, StructuredBuffer<int> items) {
        return items[i] + 500;
    }"""
    source = shader("StructuredBuffer<int>", INTEGER + "\n" + direct).replace(
        "sampleAt(1.5, values)", "sampleAt(2, values)"
    )
    buffers = [("i", [2, 8, 13]), ("i", [-1, -1])]
    values = kernel_values(tmp_path, source, "opengl", buffers, 1, suffix=".cgl")
    assert list(values[1]) == [508, 513]
