"""Reference parameters that SPIR-V functions take by value because no call writes them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# Methods that only read their structure call each other: written into their callers they would be 4 ** 5 copies.
METHODS = _HEADER + """
struct Context {
  float a; float2 b; float table[4];
  float f0(float x) { return x * a + b.y + table[int(x) & 3]; }
  float f1(float x) { return f0(x) + f0(x + 1) + f0(x + 2) + f0(x + 3); }
  float f2(float x) { return f1(x) + f1(x + 1) + f1(x + 2) + f1(x + 3); }
  float f3(float x) { return f2(x) + f2(x + 1) + f2(x + 2) + f2(x + 3); }
  float f4(float x) { return f3(x) + f3(x + 1) + f3(x + 2) + f3(x + 3); }
  float f5(float x) { return f4(x) + f4(x + 1) + f4(x + 2) + f4(x + 3); }
};
kernel void k(device float* o [[buffer(0)]]) {
  Context c; c.a = 0.5; c.b = float2(1, 0.25);
  for (int i = 0; i < 4; i++) { c.table[i] = i; }
  o[0] = c.f5(1);
}
"""

# What each function does to its references, and which variables the calls give them.
WRITES = _HEADER + """
struct S { float x; float y; float v[3]; };
void both(thread S& a, thread S& b) { b.x += 1; b.y = a.x; }
void pass_both(thread S& a, thread S& b) { both(a, b); }
float reads(thread S& a) { return a.x * 10 + a.y; }
void steps(thread S& a) { a.x++; }
float passes(thread S& a, int i) { steps(a); return a.x + a.v[i]; }
float splits(thread S& a) { float whole; float rest = modf(a.y, whole); return rest + whole * 100; }
float gives(thread S& a) { float rest = modf(7.5, a.x); return rest; }
void through(thread S& a) { thread float& r = a.y; r = 3; }
float hidden(thread S& a) { float t = a.x; { S a; a.x = 5; t += a.x; } return t; }
float shared(threadgroup S& a, threadgroup S& b) { b.x = 9; return a.x; }
kernel void k(device float* o [[buffer(0)]]) {
  threadgroup S g[2]; g[0].x = 4;
  S s; s.x = 1; s.y = 2; for (int i = 0; i < 3; i++) { s.v[i] = i; }
  S t = s;
  pass_both(s, s); o[0] = s.x; o[1] = s.y;
  both(t, s); o[2] = s.x; o[3] = s.y;
  o[4] = reads(s);
  o[5] = passes(t, 2); o[6] = t.x;
  s.y = 4.25; o[7] = splits(s);
  o[8] = gives(s); o[9] = s.x;
  through(t); o[10] = t.y;
  o[11] = hidden(t);
  o[12] = shared(g[0], g[0]);
}
"""


def _close(found, expected):
    assert found == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_methods_that_only_read(tmp_path, target):
    def level(n, x):
        if n == 0:
            return x * 0.5 + 0.25 + (int(x) & 3)
        return sum(level(n - 1, x + i) for i in range(4))

    (values,) = kernel_values(tmp_path, METHODS, target, [("f", [0.0])], 1)
    _close(values, [level(5, 1.0)])


@pytest.mark.parametrize(
    "index, last", [("int(x) & 1", 1), ("3 & int(x)", 3), ("int(x) & 7", None)]
)
def test_rust_table_index_needs_a_known_bound(tmp_path, index, last):
    path = tmp_path / "k.metal"
    path.write_text(
        METHODS.replace("int(x) & 3", index).replace("c.table[i]", "c.table[i & 3]")
    )
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    # A store still needs an assignable place, even with a bounded index.
    assert "c.table[(i & 3) as usize] =" in code
    read = next(line for line in code.splitlines() if "self_.table[" in line)
    if last is None:
        # Seven is outside the four-element table. Keep the bounds check.
        assert "& 7) as usize]" in read
        assert "match " not in read
    else:
        assert "match " in read
        assert read.count("cgl_rule_sat_ftoi(x)") == 1
        for i in range(last):
            assert f"{i} => self_.table[{i}]" in read
        assert f"_ => self_.table[{last}]" in read


def test_spirv_calls_methods_that_only_read(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(METHODS)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert code.count("OpFunctionCall") < 30
    assert code.count("\n") < 1000


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_references_that_are_written(tmp_path, target):
    source = WRITES
    if target == "wgsl":
        # Its functions take no pointer to a member, and no local with the name of a reference.
        source = source.replace(
            "float rest = modf(7.5, a.x)", "float rest = 0.5; a.x = 7"
        ).replace("{ S a; a.x = 5; t += a.x; }", "t += 5;")
    (values,) = kernel_values(tmp_path, source, target, [("f", [0.0] * 13)], 1)
    _close(values, [2, 2, 3, 1, 31, 4, 2, 400.25, 0.5, 7, 3, 7, 9])
