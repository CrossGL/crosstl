"""CrossGL ``out``/``inout`` parameters keep their copy-back in Rust output (GLSL 4.60 section 6.1.1)."""

import re
import shutil
import subprocess

import pytest

import crosstl
import crosstl.translator
from crosstl.translator.codegen.rust_codegen import RustCodeGen
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

PROBE = """
shader RustOutputParameters {
    struct Pair {
        int a;
        int b;
    }

    void addTo(inout int total, int amount) {
        total = total + amount;
    }

    int clampValue(inout int value, out int steps) {
        steps = 0;
        if (value > 10) {
            value = 10;
            steps = 1;
            return 100 + value;
        }
        value = value + 1;
        steps = 2;
        return value;
    }

    void forward(inout int total) {
        addTo(total, 5);
        if (total > 100) {
            return;
        }
        addTo(total, 1);
    }

    void swapPair(inout Pair p) {
        int t = p.a;
        p.a = p.b;
        p.b = t;
    }

    int viaReturn(inout int v) {
        int s;
        return clampValue(v, s) * 2 + s;
    }

    int calc(int seed) {
        int total = seed;
        addTo(total, 3);
        forward(total);
        Pair p;
        p.a = 1;
        p.b = 2;
        swapPair(p);
        addTo(p.a, 10);
        int values[3];
        values[0] = 1;
        values[1] = 2;
        values[2] = 3;
        addTo(values[1], 40);
        int steps;
        int big = 50;
        int r1 = clampValue(big, steps);
        int small = 4;
        int steps2;
        int r2 = clampValue(small, steps2);
        int q = 20;
        int r3 = viaReturn(q);
        return total + p.a * 3 + p.b * 7 + values[1] * 11 + r1 * 13 + big * 17
            + steps * 19 + r2 * 23 + small * 29 + steps2 * 31 + r3 * 37 + q * 41;
    }

    compute {
        layout(local_size_x = 1) in;
        void main() {
            int v = calc(1);
        }
    }
}
"""

# GLSL semantics: total 10, p = (12, 1), values[1] 42, r1 110 with big 10 and steps 1,
# r2 5 with small 5 and steps2 2, r3 221 with q 10.
EXPECTED = (
    10
    + 12 * 3
    + 1 * 7
    + 42 * 11
    + 110 * 13
    + 10 * 17
    + 1 * 19
    + 5 * 23
    + 5 * 29
    + 2 * 31
    + 221 * 37
    + 10 * 41
)


def _generate(source):
    return RustCodeGen().generate(crosstl.translator.parse(source))


def _compact(code):
    return re.sub(r"\s+", " ", code)


def test_output_parameters_are_mutable_references_with_copy_back():
    code = _compact(_generate(PROBE))
    assert "pub fn addTo(total_ref: &mut i32, amount: i32)" in code
    assert "let mut total: i32 = *total_ref;" in code
    assert "total = (total + amount); *total_ref = total; }" in code
    assert "pub fn clampValue(value_ref: &mut i32, steps_ref: &mut i32)" in code
    assert (
        "let return_value = (100 + value); *value_ref = value; *steps_ref = steps; "
        "return return_value;" in code
    )
    assert "*total_ref = total; return;" in code
    assert "addTo(&mut total, 3);" in code
    assert "addTo(&mut p.a, 10);" in code
    assert "swapPair(&mut p);" in code
    assert "clampValue(&mut big, &mut steps)" in code
    assert "let mut q: i32 = 20;" in code


def _run_calc(tmp_path, functions):
    """What ``calc(1)`` returns when rustc compiles the generated ``functions``."""
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("rustc is not installed")
    program = tmp_path / "probe.rs"
    program.write_text(
        functions + '\nfn main() { println!("{}", calc(1)); }\n', encoding="utf-8"
    )
    binary = tmp_path / "probe"
    compiled = subprocess.run(
        [rustc, "--edition", "2021", "-A", "warnings", str(program), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr
    ran = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    return int(ran.stdout)


def test_output_parameters_match_crossgl_semantics(tmp_path):
    code = _generate(PROBE)
    functions = code[code.index("#[derive") : code.index("// Compute Shader")]
    assert _run_calc(tmp_path, functions) == EXPECTED


SHARED_VARIABLES = """
shader SharedVariables {
    var<private> count: i32;
    const int LIMIT = 3;

    int two(inout int a, inout int b, int c) {
        a = a + 1;
        b = b * (2 + c);
        return a * b;
    }

    int next(int step) {
        count = count + step;
        return count;
    }

    int calc(int seed) {
        int q = 2;
        int both = two(q, q, q);
        int a[2];
        a[0] = 1;
        a[1] = 4;
        int elements = two(a[0], a[1], a[0] + a[1]);
        count = seed;
        int nested = next(next(count + LIMIT));
        return both + q * 100 + elements * 1000 + a[0] * 100000 + a[1] * 1000000
            + nested * 100000000;
    }

    compute {
        layout(local_size_x = 1) in;
        void main() {
            int v = calc(1);
        }
    }
}
"""


def test_arguments_that_share_a_variable_keep_copy_in_copy_out(tmp_path):
    """Both copies of ``q`` start at 2, the last one stored wins, and ``count`` is one variable for every function."""
    source = tmp_path / "shared.cgl"
    source.write_text(SHARED_VARIABLES, encoding="utf-8")
    program = crosstl.translate(str(source), backend="rust", format_output=False)
    assert "calc(count_ref: &mut i32, seed: i32)" in _compact(program)
    start = program.index("pub fn two")
    functions = (
        "const LIMIT: i32 = 3;\n"
        + program[start:]
        .replace("calc(", "calc_with(")
        .replace("fn main(", "fn kernel(")
        .replace("#[spirv(compute(threads(1, 1, 1)))]", "")
        + "\nfn calc(seed: i32) -> i32 { let mut count = 0; calc_with(&mut count, seed) }"
    )
    # two(q, q, q) = 3 * 8, then q = 8; two(a[0], a[1], 5) = 2 * 28; next(1 + 3) = 5, next(5) = 10.
    assert _run_calc(tmp_path, functions) == (
        24 + 800 + 56 * 1000 + 2 * 100000 + 28 * 1000000 + 10 * 100000000
    )


def test_a_swizzle_is_copied_to_an_output_parameter_and_back():
    code = _compact(_generate(_call_source("vec4 v;", "setPair(v.yx);")))
    assert re.search(
        r"let mut (\w+) = Vec2::new\(v\.y, v\.x\); let (\w+) = setPair\(&mut \1\); "
        r"\{ let (\w+) = \1; v\.y = \3\.x; v\.x = \3\.y; \}; \2",
        code,
    )


def test_reference_names_avoid_existing_identifiers():
    source = """
    shader Names {
        void bump(inout int x) {
            int x_ref = 2;
            x = x + x_ref;
        }
        compute {
            layout(local_size_x = 1) in;
            void main() {
                int x = 1;
                bump(x);
            }
        }
    }
    """
    code = _compact(_generate(source))
    assert "pub fn bump(x_ref_1: &mut i32)" in code
    assert "let mut x: i32 = *x_ref_1;" in code
    assert "*x_ref_1 = x;" in code


def _call_source(declarations, call):
    return f"""
    shader Refused {{
        void setPair(out vec2 r) {{
            r = vec2(1.0, 2.0);
        }}
        void addTo(inout int total, int amount) {{
            total = total + amount;
        }}
        void both(inout int a, inout int b) {{
            a = b;
        }}
        compute {{
            layout(local_size_x = 1) in;
            void main() {{
                {declarations}
                {call}
            }}
        }}
    }}
    """


@pytest.mark.parametrize(
    "declarations, call, reason",
    [
        ("vec4 v;", "setPair(v.xx);", r"swizzle \.xx"),
        ("int t = 1;", "addTo(t + 1, 2);", "not a local variable"),
    ],
)
def test_unborrowable_output_arguments_are_refused(declarations, call, reason):
    with pytest.raises(RustLoweringRefused, match=reason):
        _generate(_call_source(declarations, call))


def test_shader_scope_output_arguments_are_refused():
    source = """
    shader Globals {
        const int LIMIT = 3;
        void addTo(inout int total, int amount) {
            total = total + amount;
        }
        compute {
            layout(local_size_x = 1) in;
            void main() {
                addTo(LIMIT, 1);
            }
        }
    }
    """
    with pytest.raises(RustLoweringRefused, match="not a local variable"):
        _generate(source)
