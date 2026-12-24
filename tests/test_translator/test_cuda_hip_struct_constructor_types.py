"""CUDA and HIP output know the type of a structure constructor.

``var p = P(vec2(1.0, 2.0), 3.0);`` left the type of ``p`` unknown. ``p.a * p.a`` was then written as an operator that
``float2`` does not have, and CUDA refused ``p`` as an ``inout`` argument because its type was ``auto``. Each case
below fails on that code for at least one of the two targets.
"""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
shader main {
    struct P { vec2 a; float b; };
    struct Outer { P p; float w; };
    void set_b(inout P p) { p.b = 4.0; }
    void set_inner(inout Outer o) { o.p.b = 5.0; }
    buffer float* results;
    compute {
        @ numthreads(1, 1, 1)
        void main() { %s }
    }
}
"""

# (the body of main, results[0])
CASES = {
    "inout argument": (
        "var p = P(vec2(1.0, 2.0), 3.0); set_b(p); results[0] = p.b;",
        4,
    ),
    "copied variable": (
        "var p = P(vec2(1.0, 2.0), 3.0); var q = p; set_b(q); results[0] = q.b + p.b;",
        7,
    ),
    "nested": (
        "var o = Outer(P(vec2(1.0, 2.0), 3.0), 1.0); set_inner(o); results[0] = o.p.b + (o.p.a + o.p.a).y;",
        9,
    ),
    "vector member": (
        "var p = P(vec2(1.0, 2.0), 3.0); vec2 z = p.a * p.a + p.a; results[0] = z.y;",
        6,
    ),
    "vector and scalar members": (
        "var p = P(vec2(1.0, 2.0), 3.0); vec2 z = p.a * p.b; results[0] = z.y;",
        6,
    ),
    "swizzle": (
        "var p = P(vec2(1.0, 2.0), 3.0); vec2 z = p.a.yx; results[0] = z.x;",
        2,
    ),
    "compound assignment": (
        "var p = P(vec2(1.0, 2.0), 3.0); p.a += vec2(1.0); results[0] = p.a.y;",
        3,
    ),
    "without a variable": (
        "results[0] = (P(vec2(1.0, 2.0), 3.0).a * 2.0).y;",
        4,
    ),
    "conditional": (
        "var p = results[0] > 1.0 ? P(vec2(1.0, 2.0), 3.0) : P(vec2(3.0, 4.0), 3.0);"
        " vec2 z = p.a + p.a; results[0] = z.y;",
        8,
    ),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("body, result", CASES.values(), ids=CASES)
def test_struct_constructor_type(tmp_path, body, result, backend):
    source = tmp_path / "program.cgl"
    source.write_text(PROGRAM % body, encoding="utf-8")
    output = crosstl.translate(str(source), backend=backend, format_output=False)
    assert run_on_host(tmp_path, output, {"results": [0]})["results"] == [result]
