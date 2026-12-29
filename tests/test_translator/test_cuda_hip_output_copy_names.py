"""The locals CUDA and HIP output copies ``out`` and ``inout`` arguments into hide no name of the program (issue #6344).

They were always called ``cgl_out_N`` and ``cgl_value``, so another argument with one of those names was read from the
new local instead. The output is plain C++ here, so the translated kernel runs on the host.
"""

import pytest

import crosstl

from .test_cuda_hip_assignment_values import HEADERS
from .test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
RWStructuredBuffer<float> o : register(u0);
%s
[numthreads(1, 1, 1)]
void compute_main() {
    int2 v = int2(1, 2);
    %s
    o[0] = v.x; o[1] = v.y; o[2] = r;
}
"""
ADD = "int add(inout int2 a, int2 b) { a += b; return a.x * 10; }"

# Each program adds 5 and 6 to ``v.yx`` through a call that copies it.
CASES = {
    "argument_like_copy": (
        ADD,
        "int2 cgl_out_0 = int2(5, 6); int r = add(v.yx, cgl_out_0);",
    ),
    "argument_like_result": (
        ADD,
        "int2 cgl_value = int2(5, 6); int r = add(v.yx, cgl_value);",
    ),
    "target_like_result": (
        ADD,
        "int2 cgl_value = v; int r = add(cgl_value.yx, int2(5, 6)); v = cgl_value;",
    ),
    "globals": (
        ADD + " static const int cgl_out_0 = 5; static const int cgl_value = 6;",
        "int r = add(v.yx, int2(cgl_out_0, cgl_value));",
    ),
    "enumerators": (
        ADD + " enum Step { cgl_out_0 = 5, cgl_value = 6 };",
        "int r = add(v.yx, int2(cgl_out_0, cgl_value));",
    ),
    "function_like_copy": (
        ADD.replace("add", "cgl_out_0"),
        "int r = cgl_out_0(v.yx, int2(5, 6));",
    ),
    "function_like_result": (
        ADD.replace("add", "cgl_value"),
        "int r = cgl_value(v.yx, int2(5, 6));",
    ),
    "both_numbered_names": (
        ADD,
        "int2 cgl_out_0 = int2(5, 0); int2 cgl_out_1 = int2(0, 6); int cgl_value = 1; int cgl_value_0 = 1;"
        " int r = add(v.yx, (cgl_out_0 + cgl_out_1) * cgl_value * cgl_value_0);",
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", CASES)
def test_copies_hide_no_name_of_the_program(tmp_path, name, backend):
    path = tmp_path / "program.hlsl"
    path.write_text(PROGRAM % CASES[name], encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"o": [0.0] * 3})
    assert result["o"] == [7, 7, 70]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_nested_copies_keep_their_own_values(tmp_path, backend):
    path = tmp_path / "program.hlsl"
    statements = "int2 w = int2(3, 4); int r = add(w.yx, add(v.yx, int2(5, 6))); v = w;"
    path.write_text(PROGRAM % (ADD, statements), encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"o": [0.0] * 3})
    assert result["o"] == [73, 74, 740]


CONSTRUCTOR = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
struct %(name)s { int x; int y; };
int add(inout ivec2 a, %(name)s b) { a += ivec2(b.x, b.y); return a.x; }
void main() {
    ivec2 v = ivec2(1, 2);
    int cgl_out_0 = 8;
    int cgl_value = 3;
    int r = add(v.yx, %(name)s(5, 6));
    o[0] = v.x; o[1] = v.y; o[2] = r; o[3] = cgl_out_0; o[4] = cgl_value;
}
"""


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", ["cgl_out_1", "cgl_value_0", "Payload"])
def test_copies_hide_no_structure(tmp_path, name, backend):
    path = tmp_path / "program.comp"
    path.write_text(CONSTRUCTOR % {"name": name}, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    result = run_on_host(tmp_path, HEADERS + code, {"data.o": [0.0] * 5})
    assert result["data.o"] == [7, 7, 7, 8, 3]
