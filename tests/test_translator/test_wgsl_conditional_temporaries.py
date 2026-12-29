"""WGSL conditionals inside larger expressions, loop headers and short-circuit operands."""

import re
import shutil
import subprocess

import pytest

import crosstl

SHADER = """
shader Nested {
    struct Pair { float a; float b; };
    compute {
        buffer float data[];
        buffer int cnt[];
        int counter;
        int bump() { counter += 1; return counter; }
        Pair pick(bool c, Pair x, Pair y) { return c ? x : y; }
        float total(Pair p) { return p.a + p.b; }
        int touch(inout int v, int w) { v += w; return v; }
        [numthreads(1, 1, 1)]
        void main() {
            Pair p; p.a = data[0]; p.b = 1.0;
            Pair q; q.a = 2.0; q.b = 3.0;
            mat2 m = mat2(1.0); mat2 n = mat2(2.0);
            bool c = data[1] > 3.0;
            int i = 0;
            BODY
        }
    }
}
"""


def _translate(tmp_path, body):
    path = tmp_path / "nested.cgl"
    path.write_text(SHADER.replace("BODY", body))
    code = crosstl.translate(str(path), backend="wgsl")
    naga = shutil.which("naga")
    if naga is not None:
        (tmp_path / "out.wgsl").write_text(code)
        result = subprocess.run(
            [naga, "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr + code
    return re.sub(r"\s+", " ", code).replace("_crosstl_chosen_", "t")


@pytest.mark.parametrize(
    "body, expected",
    [
        ("data[2] = total(c ? q : p);", "else { t0 = p; } data[2] = total(t0);"),
        (
            "vec2 v = (c ? m : n) * vec2(1.0, 2.0); data[2] = v.x;",
            "var v: vec2<f32> = (t0 * vec2<f32>(1.0, 2.0));",
        ),
        (
            "data[2] = 1.0 + (c ? total(i > 1 ? p : q) : 2.0);",
            "if (c) { var t1: Pair; if ((i > 1)) { t1 = p; } else { t1 = q; } t0 = total(t1); } else { t0 = 2.0; }",
        ),
        ("if (c && i++ > 0) { cnt[2] = i; }", "} else { t0 = false; } if (t0) {"),
        ("bool b = c || bump() + i++ > 0; cnt[2] = int(b);", "{ t0 = true; } else {"),
        (
            "if (i > 3) { cnt[2] = 1; } else if ((c ? bump() : 0) > 1) { cnt[3] = 1; }",
            "} else { var t0: i32; if (c) { t0 = bump(); } else { t0 = 0; } if ((t0 > 1)) {",
        ),
        (
            "while ((c ? bump() : 9) < 4) { i++; }",
            "loop { var t0: i32; if (c) { t0 = bump(); } else { t0 = 9; } if (!(t0 < 4)) { break; }",
        ),
        (
            "for (int k = 0; k < 5; k += 1 + (c ? bump() : 1)) { if (k == 3) continue; cnt[4] += k; }",
            "continuing { var t0: i32; if (c) { t0 = bump(); } else { t0 = 1; } k += (1 + t0); }",
        ),
        (
            "for (int k = 1 + (c ? bump() : 0); k < 5; k++) { cnt[4] += k; }",
            "var k: i32 = (1 + t0); for (; (k < 5); k += 1) {",
        ),
        (
            "do { i++; } while (1 + (c ? bump() : 0) < 3);",
            "else { t0 = 0; } break if !((1 + t0) < 3);",
        ),
        (
            "switch (c ? bump() : 1) { case 1: cnt[6] = 1; break; default: break; }",
            "else { t0 = 1; } switch (t0) {",
        ),
    ],
)
def test_nested_conditionals_become_statements(tmp_path, body, expected):
    assert expected in _translate(tmp_path, body)


@pytest.mark.parametrize(
    "body, expected",
    [
        (
            "cnt[2] = bump() * (c ? bump() : 2);",
            "let t0: i32 = bump(); var t1: i32;",
        ),
        ("cnt[2] = i + (c ? i++ : 2);", "let t0: i32 = i; var t1: i32;"),
        ("cnt[2] = touch(i, c ? bump() : 2);", "cnt[2] = touch(&i, t0);"),
    ],
)
def test_earlier_operands_keep_their_values(tmp_path, body, expected):
    assert expected in _translate(tmp_path, body)


def test_returned_structure_conditional_returns_from_each_branch(tmp_path):
    code = _translate(tmp_path, "data[2] = pick(c, p, q).a;")
    assert "if (c) { return x; } else { return y; }" in code


def test_plain_conditionals_keep_select(tmp_path):
    code = _translate(tmp_path, "cnt[2] = 1 + (c && i > 0 ? i : 2);")
    assert "select(2, i, (c && (i > 0)))" in code and "t0" not in code
