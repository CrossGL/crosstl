"""The ``half`` values in the brace list of a structure, a nested array or a matrix are rounded.

Only a ``half`` vector and a one-dimensional ``half`` array in a declaration were. ``S s = {{x, 1.0}, x, x};`` left
binary32 values in the ``half`` members of WGSL and SPIR-V output, and a list for a ``half`` matrix was refused.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.semantics.half import HalfFloatUnsupportedError

PROGRAM = textwrap.dedent("""
    shader Probe {
        struct Inner { half a; float b; };
        struct S { half2 v; half h; float f; };
        struct T { Inner inner; half r[2]; };
        struct M { f16mat2x2 m; half h; };
        const float K = 0.1;
        %s
        buffer S* items;
        buffer float* values;
        compute {
            layout(local_size_x = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = values[i];
                %s
            }
        }
    }
""")

VALIDATORS = {
    "wgsl": (["naga", "out.wgsl"],),
    "vulkan": (
        ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.1", "out.spv"],
    ),
}

X = "cgl_half_round(f32(x))"
TENTH = "0.0999755859375"
S_VALUE = f"S(vec2<f32>({X}, 1.0), {X}, x)"
COLUMNS = f"mat2x2<f32>(vec2<f32>({X}, {TENTH}), vec2<f32>(1.0, {X}))"

# (functions and constants, statements, the value in WGSL output, calls of the rounding function in SPIR-V output)
CASES = {
    "structure": ("", "S s = {{x, 1.0}, x, x}; values[i] = s.f;", S_VALUE, 2),
    "assigned": ("", "S s; s = {{x, 1.0}, x, x}; values[i] = s.f;", S_VALUE, 2),
    "stored": ("", "items[i] = {{x, 1.0}, x, x};", S_VALUE, 2),
    "constructor": ("", "S s = S({x, 1.0}, x, x); values[i] = s.f;", S_VALUE, 2),
    "short": (
        "",
        "S s = {{x, 1.0}}; values[i] = s.f;",
        f"S(vec2<f32>({X}, 1.0), f32(), f32())",
        1,
    ),
    "array of structures": (
        "",
        "S s[1] = {{{x, 1.0}, x, x}}; values[i] = s[0].f;",
        f"array<S, 1>({S_VALUE})",
        2,
    ),
    "nested": (
        "",
        "T t = {{x, x}, {x, 0.1}}; values[i] = t.inner.b;",
        f"T(Inner({X}, x), array({X}, {TENTH}))",
        2,
    ),
    "nested array": (
        "",
        "half a[2][2] = {{x, 0.1}, {1.0, x}}; values[i] = float(a[0][0]);",
        f"(array<f32, 2>({X}, {TENTH}), array<f32, 2>(1.0, {X}))",
        2,
    ),
    "assigned array": (
        "",
        "half a[2]; a = {x, 0.1}; values[i] = float(a[0]);",
        f"array({X}, {TENTH})",
        1,
    ),
    "constant": (
        "const S G = {{K, 1.0}, 0.1, 0.1};",
        "values[i] = G.f + x;",
        f"S(vec2<f32>({TENTH}, 1.0), {TENTH}, 0.1)",
        0,
    ),
    "matrix": (
        "",
        "f16mat2x2 m = {{x, 0.1}, {1.0, x}}; values[i] = float(m[0].x);",
        COLUMNS,
        2,
    ),
    "assigned matrix": (
        "",
        "f16mat2x2 m; m = {{x, 0.1}, {1.0, x}}; values[i] = float(m[0].x);",
        COLUMNS,
        2,
    ),
    "matrix member": (
        "",
        "M m = {{{x, 0.1}, {1.0, x}}, x}; values[i] = float(m.h);",
        f"M({COLUMNS}, {X})",
        3,
    ),
}


def translate(tmp_path, backend, shader, body):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % (shader, body))
    output = crosstl.translate(str(path), backend=backend, format_output=False)
    (tmp_path / ("out.wgsl" if backend == "wgsl" else "out.spvasm")).write_text(output)
    for command in VALIDATORS[backend]:
        if shutil.which(command[0]):
            checked = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


@pytest.mark.parametrize("shader, body, expected, calls", CASES.values(), ids=CASES)
def test_wgsl_rounds_each_half(tmp_path, shader, body, expected, calls):
    assert f"{expected};" in translate(tmp_path, "wgsl", shader, body)


@pytest.mark.parametrize("shader, body, expected, calls", CASES.values(), ids=CASES)
def test_spirv_rounds_each_half(tmp_path, shader, body, expected, calls):
    output = translate(tmp_path, "vulkan", shader, body)
    assert output.count("OpFunctionCall") == calls


def test_returned_and_passed_lists(tmp_path):
    functions = (
        "S make(float x) { return {{x, 1.0}, x, x}; } float take(S s) { return s.f; }"
    )
    body = "S s = make(x); values[i] = take({{x, 1.0}, x, x}) + s.f;"
    output = translate(tmp_path, "wgsl", functions, body)
    assert f"return {S_VALUE};" in output
    # An argument is a constructor before the halves are rounded, so its vector is rounded as a whole.
    assert f"take(S(cgl_half_round2(vec2<f32>(x, 1.0)), {X}, x))" in output
    # Two values rounded in make, two in the argument, two inside cgl_half_round2, and the calls of make and take.
    output = translate(tmp_path, "vulkan", functions, body)
    assert output.count("OpFunctionCall") == 8


def test_values_that_are_half_already_are_unchanged(tmp_path):
    body = "half h = half(x); S s = {{h, 1.0}, h, x}; values[i] = s.f;"
    assert "S(vec2<f32>(h, 1.0), h, x);" in translate(tmp_path, "wgsl", "", body)


def test_wgsl_refuses_a_double_value(tmp_path):
    # Rounding to float first can give another half than rounding once.
    with pytest.raises(HalfFloatUnsupportedError, match="a double converted to half"):
        translate(tmp_path, "wgsl", "", "S s = {{x, 1.0}, double(x), x};")


def test_spirv_rounds_a_double_value_once(tmp_path):
    body = "S s = {{x, 1.0}, double(x) * double(x), x}; values[i] = float(s.h);"
    assert "significand" in translate(tmp_path, "vulkan", "", body)
