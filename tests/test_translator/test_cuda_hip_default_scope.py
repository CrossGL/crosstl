"""Names in omitted CUDA and HIP arguments bind at the function declaration."""

import pytest

import crosstl
from tests.kernel_value_helpers import run_code

_DECLARATION = """constexpr int M = 6;
__host__ __device__ constexpr int read(int i, int j = M) { return i + j; }
"""
_CALLS = """
    o[0] = read(3);
    o[1] = read(M);
    o[2] = read(M, M);
    o[3] = M;
"""


def _translate(tmp_path, language, source, target):
    path = tmp_path / f"scope.{language}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("language", ["cu", "hip"])
@pytest.mark.parametrize("caller", ["local", "parameter", "block"])
@pytest.mark.parametrize("saved", [False, True])
def test_global_default_is_independent_of_the_callers_scope(
    tmp_path, language, caller, saved
):
    if caller == "parameter":
        caller_code = (
            "__device__ void write(int* o, int M) {" + _CALLS + "}\n"
            'extern "C" __global__ void k(int* o) { write(o, 3); }'
        )
    else:
        body = "int M = 3;" + _CALLS
        if caller == "block":
            body = "int M_2 = 41; {" + body + "} o[4] = M_2; o[5] = M;"
        caller_code = 'extern "C" __global__ void k(int* o) {' + body + "}"
    source = _DECLARATION + caller_code
    if saved:
        source = _translate(tmp_path, language, source, "cgl")
        language = "cgl"
    code = _translate(tmp_path, language, source, "vulkan")
    (words,) = run_code(tmp_path, None, code, [("i", [-1] * 7)], 1)
    end = [41, 6] if caller == "block" else [-1, -1]
    assert words == [9, 9, 6, 3, *end, -1]


@pytest.mark.parametrize("language", ["cu", "hip"])
def test_default_on_earlier_declaration_and_member_access(tmp_path, language):
    source = """constexpr int M = 6;
struct S { int M; };
__device__ int offset(int i, int j = M + 1);
__device__ int offset(int i, int j) { return i + j; }
extern "C" __global__ void k(int* o) {
    int M = 3;
    S s;
    s.M = 4;
    o[0] = offset(M);
    o[1] = offset(s.M, M);
    o[2] = offset(M, s.M);
}"""
    code = _translate(tmp_path, language, source, "vulkan")
    (words,) = run_code(tmp_path, None, code, [("i", [-1] * 4)], 1)
    assert words == [10, 7, 7, -1]


@pytest.mark.parametrize("language", ["cu", "hip"])
def test_explicit_calls_do_not_require_a_rename(tmp_path, language):
    source = _DECLARATION + """
extern "C" __global__ void k(int* o) {
    int M = 3;
    o[0] = read(M, M);
}"""
    code = _translate(tmp_path, language, source, "cgl")
    assert "read(M, M)" in code
