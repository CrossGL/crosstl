"""WebGL 2 forbids structure-valued conditionals even in GLSL ES 3.00."""

import re
import struct

import pytest

import crosstl
from tests.test_translator.test_webgl_buffer_textures import accepted, draw

SOURCE = """
shader Probe {
    struct Pair { float a; float b; };
    HELPERS
    fragment {
        vec4 main(vec4 pos @ gl_FragCoord) @ gl_FragColor {
            int k = int(pos.x);
            Pair a = Pair(1.0, 2.0);
            Pair b = Pair(4.0, 8.0);
            BODY
            return vec4(r.a, r.b, float(k), 3.0);
        }
    }
}
"""

PICK = """
Pair pick(inout int x, Pair p, int n) {
    x += n;
    return p;
}
"""
BRANCH = "k++ > 7 ? pick(k, a, 1) : pick(k, b, 3)"


def _translate(tmp_path, body, helpers="", target="webgl"):
    path = tmp_path / "select.cgl"
    path.write_text(SOURCE.replace("HELPERS", helpers).replace("BODY", body))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "body,helpers",
    [
        ("Pair r = k > 7 ? a : b;", ""),
        ("Pair r = Pair((k > 7 ? a : b).a, b.b);", ""),
        ("Pair r = keep(k > 7 ? a : b);", "Pair keep(Pair p) {return p;}"),
        (
            "Pair r = choose(k,a,b);",
            "Pair choose(int k, Pair a, Pair b) {return k > 7 ? a : b;}",
        ),
        ("Pair r = a; for (Pair p = k > 7 ? a : b; k >= 0; k++) { r = p; break; }", ""),
        (
            "Pair values[2]; values[0]=a; values[1]=b; Pair r = k>7 ? values[0] : values[1];",
            "",
        ),
    ],
)
def test_struct_selection_uses_a_scalar_conditional(tmp_path, body, helpers):
    code = _translate(tmp_path, body, helpers)
    assert "Pair crossgl_selected;" in code
    assert code.count("crossgl_selected = ") == 2
    assert "), true) :" in code and "), false))" in code
    accepted(code)


@pytest.mark.parametrize(
    "helpers,body",
    [
        ("uniform int crossgl_selected;", "Pair r = k > crossgl_selected ? a : b;"),
        (
            "Pair crossgl_selected(Pair p) { return p; }",
            "Pair r = k > 7 ? crossgl_selected(a) : b;",
        ),
        ("", "int crossgl_selected=7; Pair r=k>crossgl_selected ? a : b;"),
    ],
)
def test_the_selection_slot_does_not_shadow_source_names(tmp_path, helpers, body):
    code = _translate(tmp_path, body, helpers)
    assert "Pair crossgl_selected;" not in code
    assert re.search(r"Pair crossgl_selected_\d+;", code)
    accepted(code)


def test_constant_structure_selection_stays_a_constant_expression(tmp_path):
    code = _translate(
        tmp_path,
        "const Pair r = false ? Pair(0.0, 0.0) : initial;",
        "const int n=3; const Pair initial = n > 2 ? Pair(1.0,2.0) : Pair(4.0,8.0);",
    )
    assert "const Pair initial" in code and "const Pair r" in code
    assert "?" not in code and "crossgl_selected" not in code
    accepted(code)


def test_other_glsl_targets_and_scalar_webgl_keep_plain_conditionals(tmp_path):
    for target in ("opengl", "gles"):
        code = _translate(tmp_path, "Pair r = k > 7 ? a : b;", target=target)
        assert "? a : b" in code and "crossgl_selected" not in code
    code = _translate(tmp_path, "Pair r = Pair(k > 7 ? a.a : b.a, b.b);")
    assert "? a.a : b.a" in code and "crossgl_selected" not in code
    accepted(code)


def test_each_nested_condition_and_chosen_branch_runs_once(tmp_path):
    code = _translate(tmp_path, f"Pair r = (k & 1) == 0 ? ({BRANCH}) : b;", PICK)
    assert len(set(re.findall(r"Pair (crossgl_selected\w*);", code))) == 2
    assert code.count("k++") == 1
    assert code.count("pick(k,") == 2
    accepted(code)
    pixels = draw({"code": code, "buffers": {}, "pixels": 16, "format": "f4"})
    for k, (a, b, final, guard) in enumerate(struct.iter_unpack("4f", pixels)):
        choose_a = k % 2 == 0 and k > 7
        assert (a, b) == ((1, 2) if choose_a else (4, 8))
        assert final == (k if k % 2 else k + 1 + (1 if choose_a else 3))
        assert guard == 3


def test_glsl_import_selects_independent_copies(tmp_path):
    path = tmp_path / "probe.frag"
    path.write_text("""#version 450
struct Pair { float a; float b; };
layout(location = 0) out vec4 color;
void main() {
    int k = int(gl_FragCoord.x);
    Pair p = Pair(1.0, 2.0);
    Pair q = Pair(4.0, 8.0);
    Pair r = k > 7 ? p : q;
    Pair s = (k & 1) == 0 ? q : p;
    s.b += 4.0;
    color = vec4(r.a, r.b, s.b, q.b);
}
""")
    code = crosstl.translate(str(path), backend="webgl", format_output=False)
    assert "? p : q" not in code and "? q : p" not in code
    accepted(code)
    pixels = draw({"code": code, "buffers": {}, "pixels": 16, "format": "f4"})
    assert list(struct.iter_unpack("4f", pixels)) == [
        (1 if k > 7 else 4, 2 if k > 7 else 8, 6 if k % 2 else 12, 8) for k in range(16)
    ]
