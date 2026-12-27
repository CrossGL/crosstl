"""HIP output names the generated structure in a pointer to a generic one.

``buffer Box<float>* boxes`` was written as ``Box<float>* boxes`` next to ``struct Box_float``, so clang reported "no
template named 'Box'" (#4200). Values, arrays and ``StructuredBuffer<Box<float>>`` already used ``Box_float``.
"""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
shader main {
    struct Box<T> { T x; };
    struct Pair<A, B> { A a; B b; };
    %s
    buffer float* results;
    compute {
        @ numthreads(1, 1, 1)
        void main() { %s }
    }
}
"""

# (declarations, statements, a line of the HIP output, results[0] for boxes that hold 5, 6 and 7)
CASES = {
    "one parameter": (
        "buffer Box<float>* boxes;",
        "boxes[2].x = 2.0; results[0] = boxes[1].x + boxes[2].x;",
        "__device__ Box_float* boxes;",
        8,
    ),
    "read-only": (
        "readonly buffer Box<float>* boxes;",
        "results[0] = boxes[1].x;",
        "__device__ const Box_float* boxes;",
        6,
    ),
    "two parameters": (
        "buffer Pair<vec2, float>* boxes;",
        "results[0] = boxes[0].a.y * boxes[0].b;",
        "__device__ Pair_vec2_float_float* boxes;",
        42,
    ),
    "nested": (
        "buffer Box<Box<float>>* boxes;",
        "results[0] = boxes[2].x.x;",
        "__device__ Box_Box_float* boxes;",
        7,
    ),
    "function parameter": (
        "buffer Box<float>* boxes; float get(Box<float>* b, uint k) { return b[k].x; }",
        "results[0] = get(boxes, 1u);",
        "__device__ float get(Box_float* b, unsigned int k)",
        6,
    ),
    "whole elements": (
        "buffer Box<float>* boxes;",
        "Box<float> b = boxes[0]; b.x += 4.0; boxes[1] = b; results[0] = boxes[1].x;",
        "__device__ Box_float* boxes;",
        9,
    ),
}


@pytest.mark.parametrize(
    "declarations, statements, expected, result", CASES.values(), ids=CASES
)
def test_pointer_to_a_generic_structure(
    tmp_path, declarations, statements, expected, result
):
    source = tmp_path / "boxes.cgl"
    source.write_text(PROGRAM % (declarations, statements), encoding="utf-8")
    output = crosstl.translate(str(source), backend="hip", format_output=False)
    assert expected in output
    assert not re.search(r"\b(?:Box|Pair)<", output)
    buffers = run_on_host(tmp_path, output, {"boxes": [5, 6, 7], "results": [0]})
    assert buffers["results"] == [result]
