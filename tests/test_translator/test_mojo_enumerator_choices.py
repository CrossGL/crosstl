"""Enumeration values that Mojo output chooses with a condition."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
typedef enum { FLAT = 0, WEAK = 1, STRONG = 2 } edge_t;
kernel void k(global float* m, global int* o) {
    edge_t e = m[0] > 1 ? STRONG : (m[0] > 0.5f ? WEAK : FLAT);
    edge_t f = FLAT;
    if (e == WEAK) f = STRONG;
    int b = m[0] > 1 ? WEAK : 2;
    o[0] = (int)e * 127 + f + (m[1] > 0 ? WEAK : FLAT);
    uint c = m[0] > 1 ? WEAK : FLAT;
    o[1] = b + c;
}
"""


@pytest.mark.skipif(bool(validators.missing("mojo")), reason="needs Mojo")
def test_enumerators_in_conditional_expressions(tmp_path):
    source = tmp_path / "edges.cl"
    source.write_text(SOURCE, encoding="utf-8")
    written = crosstl.translate(str(source), backend="mojo")
    result = validators.validate("mojo", written, "compute")
    assert result.accepted, result.log
