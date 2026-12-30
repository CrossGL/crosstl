"""Arrays copied out of function results and out of indexed structures, for targets that cannot assign an array.

Metal, CUDA, HIP and OpenCL C copy an array element by element. The call or the index that the source evaluates once
must not run for each element.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#version 460
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Values { float values[]; };
struct Row { float cells[3]; int count; };
struct Table { Row rows[2]; };
int calls = 0;
Row filled(float x) {
    Row row;
    for (int i = 0; i < 3; ++i) row.cells[i] = x + float(i);
    row.count = 3;
    return row;
}
Row counted(float x) { calls++; return filled(x * float(calls)); }
Table both(float x) { Table t; t.rows[0] = filled(x); t.rows[1] = filled(x * 2.0); return t; }
float[3] cells_of(float x) { return filled(x).cells; }
void main() {
    float a[3];
    float b[3] = both(4.0).rows[1].cells;
    a = filled(10.0).cells;
    values[0] = a[1] + b[2];
    a = counted(20.0).cells;
    b = cells_of(30.0);
    values[1] = a[2] + b[0];
    values[2] = float(calls);
    Row rows[3];
    uint i = 0u;
    rows[i++].cells = a;
    rows[i++].cells = b;
    rows[i++] = filled(5.0);
    values[3] = float(i);
    values[4] = rows[0].cells[2] + rows[1].cells[2];
    a = rows[--i].cells;
    values[5] = a[0] + float(i);
    values[6] = both(7.0).rows[1].cells[2];
}
"""
EXPECTED = [21, 52, 1, 3, 54, 7, 16]


@pytest.mark.parametrize("target, suffix", [("metal", ".metal"), ("opencl", ".cl")])
def test_the_translation_computes_the_same_values(tmp_path, target, suffix):
    path = tmp_path / "copies.comp"
    path.write_text(SOURCE.lstrip(), encoding="utf-8")
    text = crosstl.translate(str(path), target, format_output=False)
    buffers = [("f", [0.0] * len(EXPECTED))]
    direct = kernel_values(tmp_path, SOURCE.lstrip(), "vulkan", buffers, 1, ".comp")
    again = kernel_values(tmp_path, text, "vulkan", buffers, 1, suffix)

    assert list(direct[0]) == EXPECTED
    assert list(again[0]) == EXPECTED


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl"])
def test_an_index_with_effects_is_evaluated_once(tmp_path, target):
    path = tmp_path / "copies.comp"
    path.write_text(SOURCE.lstrip(), encoding="utf-8")
    text = crosstl.translate(str(path), target, format_output=False)

    assert len(re.findall(r"\bi\s*\+\+", text.split("rows[3]", 1)[1])) == 3
