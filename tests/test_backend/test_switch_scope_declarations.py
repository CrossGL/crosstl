"""A variable declared under one label of a C switch is in scope under the labels that follow.

Each clause of a CrossGL switch is its own scope, so the importers used to resolve a use in a later clause to an outer
variable of the same name, or to nothing. In issue 2232 the program wrote its input buffer instead of a local array.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

SHARED_ARRAY = """
    switch (values[1]) {
        case 0: ;
            uint t[2];
            t[0] = 9;
            result[1] = t[0];
            break;
        case 3:
            t[0] = 11;
            result[1] = t[0];
            break;
        default:
            result[1] = 0;
            break;
    }
    result[0] = t;
"""

SOURCES = {
    "metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k(device uint* values [[buffer(0)]], device uint* result [[buffer(1)]]) {{ uint t = 5; {} }}"
    ),
    "hlsl": (
        "RWStructuredBuffer<uint> values : register(u0);\nRWStructuredBuffer<uint> result : register(u1);\n"
        "[numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) {{ uint t = 5; {} }}"
    ),
    "comp": (
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer A {{ uint values[]; }};\n"
        "layout(std430, binding = 1) buffer B {{ uint result[]; }};\nvoid main() {{ uint t = 5; {} }}"
    ),
    "cu": (
        "typedef unsigned uint;\n__global__ void k(uint* values, uint* result) {{ uint t = 5; {} }}"
    ),
    "hip": (
        "typedef unsigned uint;\n__global__ void k(uint* values, uint* result) {{ uint t = 5; {} }}"
    ),
    "cl": (
        "__kernel void k(__global uint* values, __global uint* result) {{ uint t = 5; {} }}"
    ),
}


def _translate(tmp_path, suffix, body, target="hlsl"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(SOURCES[suffix].format(body))
    return crosstl.translate(str(path), backend=target, format_output=False)


def _helper(tmp_path, body, target="metal"):
    path = tmp_path / "helper.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"int pick(int k, int w) {{ int r = 0; {body} return r; }}\n"
        "kernel void run(device int* v [[buffer(0)]], uint i [[thread_position_in_grid]]) "
        "{ v[i] = pick(v[i], int(i)); }\n"
    )
    output = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", output)


@pytest.mark.parametrize("suffix", list(SOURCES))
def test_later_case_uses_the_variable_an_earlier_case_declares(tmp_path, suffix):
    output = re.sub(r"\s+", " ", _translate(tmp_path, suffix, SHARED_ARRAY, "cgl"))
    declaration = re.search(r"\bt_1\b[^;]*;", output)
    assert declaration and declaration.start() < output.index("switch")
    assert "t_1[0] = 9;" in output and "t_1[0] = 11;" in output
    assert not re.search(r"\bt\[", output)


@pytest.mark.parametrize("suffix", list(SOURCES))
def test_shared_case_variables_compile_as_hlsl(tmp_path, suffix):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    shader = tmp_path / "out.hlsl"
    shader.write_text(_translate(tmp_path, suffix, SHARED_ARRAY))
    completed = subprocess.run(
        [dxc, "-T", "cs_6_2", "-E", "CSMain", str(shader)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_local_array_does_not_write_the_buffer_it_hides(tmp_path):
    path = tmp_path / "hidden.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void selected(const device uint* values [[buffer(0)]], device uint* result [[buffer(1)]]) {\n"
        "  switch (values[1]) {\n"
        "    case 0: uint values[2]; values[0] = 9; result[1] = values[0]; break;\n"
        "    case 3: values[0] = 11; result[1] = values[0]; break;\n"
        "  }\n  result[0] = values[0];\n}\n"
    )
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "const device uint* values [[buffer(0)]]" in output
    assert "switch (values[1])" in output
    assert "values_1[0] = 11;" in output
    assert "result[0] = values[0];" in output


def test_name_used_once_keeps_its_name(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { case 1: int a; a = w; r = a; break; case 2: a = 3; r = a; }",
    )
    assert "int a; switch (k)" in output
    assert "a_1" not in output


def test_initializer_runs_under_its_own_label_only(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { default: int a = w; r = a; break; case 2: a = 3; r = a; }",
    )
    assert "int a; switch (k) { default: { a = w; r = a; break; }" in output


def test_inner_declarations_of_the_same_name_stay_apart(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { case 1: int a; a = w; r = a; break;"
        " case 2: { int a = 7; r = a; } for (int a = 0; a < 2; a++) r += a; a = 3; r += a; }",
    )
    assert "int a_1; switch (k)" in output
    assert "int a = 7; r = a;" in output
    assert "for (int a = 0; a < 2; a++) { r += a; }" in output
    assert "a_1 = 3; r += a_1;" in output


def test_two_switches_get_two_variables(tmp_path):
    switch = "switch (k) {{ case 1: {0} a; a = w; break; case 2: a = 3; r += int(a); }}"
    output = _helper(tmp_path, switch.format("int") + switch.format("float"))
    assert "int a_1; switch (k)" in output
    assert "float a; switch (k)" in output


def test_nested_switch_uses_the_outer_variable(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { case 1: int a; a = w; break;"
        " case 2: switch (w) { case 0: a = 4; r = a; break; default: int b; b = 2; case 7: b = 1; r = b; } }",
    )
    assert "int a; switch (k)" in output
    assert "int b; switch (w)" in output
    assert "a = 4; r = a;" in output


def test_switch_that_shares_nothing_is_unchanged(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { case 1: { int a = w; r = a; break; } case 2: int a; a = 3; r = a; }",
    )
    assert "case 2: { int a; a = 3; r = a; }" in output
    assert "a_1" not in output


def test_a_switch_as_the_statement_of_an_if(tmp_path):
    output = _helper(
        tmp_path,
        "if (w > 0) switch (k) { case 1: int a; a = w; break; case 2: a = 3; r = a; }",
    )
    assert "if (w > 0) { int a; switch (k)" in output


def test_assignment_only_switch_skips_name_collection(tmp_path, monkeypatch):
    from crosstl.backend import switch_scope_declarations as scopes

    def unexpected(_root):
        pytest.fail(
            "neither an assignment nor a final-clause declaration can be shared"
        )

    monkeypatch.setattr(scopes, "_names", unexpected)
    output = _helper(
        tmp_path,
        "switch (k) { case 0: r = w; break; default: int a; a = 7; r = a; }",
    )
    assert "default: { int a; a = 7; r = a; }" in output


def test_only_the_nested_switch_has_a_shared_declaration(tmp_path):
    output = _helper(
        tmp_path,
        "switch (k) { case 0: r = 0; break; default:"
        " switch (w) { default: int a; a = k; break; case 1: a = 5; r = a; } }",
    )
    assert "default: { int a; switch (w)" in output
    assert "case 1: { a = 5; r = a; }" in output
