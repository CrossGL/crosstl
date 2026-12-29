"""``->`` binds tighter than the operators in front of it, so the pointer keeps its parentheses in CUDA and HIP."""

import pytest

import crosstl
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SOURCE = """
struct Pair { float a; float b; };
__global__ void compute_main(Pair* p, float* o, int n) {
    STATEMENT
}
"""
# Calls the kernel with the pairs {0, 1}, {2, 3} and {4, 5}.
CALLER = """
static float* result;
void compute_main() {
    static Pair pairs[3] = {{0, 1}, {2, 3}, {4, 5}};
    compute_main(pairs, result, 3);
}
"""
# A statement, how it is written, and the value of o[0] after it.
CASES = [
    ("o[0] = (++p)->b;", "(++p)->b", 3),
    ("o[0] = (p++)->b; o[0] += p->a;", "(p++)->b", 3),
    ("++p; o[0] = (--p)->b;", "(--p)->b", 1),
    ("o[0] = (&p[1])->a;", "(&p[1])->a", 2),
    ("(++p)->a = 7; o[0] = p->a;", "(++p)->a = 7", 7),
    ("o[0] = (*&p)->b;", ")->b", 1),
]


def translate(tmp_path, statement, target):
    path = tmp_path / "program.cu"
    path.write_text(SOURCE.replace("STATEMENT", statement), encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("statement, written, value", CASES)
def test_the_pointer_keeps_its_parentheses(tmp_path, statement, written, value, target):
    code = translate(tmp_path, statement, target)
    assert written in code
    results = host.run_on_host(tmp_path, code + CALLER, {"result": [0.0]})
    assert results["result"] == [value]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_plain_pointer_gets_none(tmp_path, target):
    code = translate(tmp_path, "o[0] = p->a; o[1] = (p + 1)->b;", target)
    assert "o[0] = p->a;" in code
    assert "o[1] = (p + 1)->b;" in code
