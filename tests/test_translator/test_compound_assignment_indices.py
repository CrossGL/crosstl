"""A signed compound assignment or step that is a statement evaluates the indices of its target once.

Targets without wrapping signed arithmetic rewrite ``t += v`` as ``t = asint(asuint(t) + asuint(v))``, which names
``t`` twice. The program's function has the name of a built-in one in half of the cases.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { int o[]; };
int NAME(inout int j) { int k = j; j = j + 1; return k; }
int five(inout int j) { j = 1; return 5; }
void main() {
    int i = 0;
    int t = 0;
    int n[2];
    int m[2][2];
    n[0] = 1;
    n[1] = 11;
    m[0][0] = 1;
    STATEMENT
    o[0] = n[0] + m[0][0];
    o[1] = n[1];
    o[2] = i;
}
"""
HLSL = (
    GLSL.replace("#version 450\nlayout(local_size_x = 1) in;\n", "")
    .replace(
        "layout(std430, binding = 0) buffer Data { int o[]; };",
        "RWStructuredBuffer<int> o : register(u0);",
    )
    .replace("void main()", "[numthreads(1, 1, 1)] void main()")
)
NAMES = ["select", "next_index"]


def translate(tmp_path, source, statement, name, backend):
    path = tmp_path / ("shader.comp" if source is GLSL else "shader.hlsl")
    path.write_text(source.replace("STATEMENT", statement).replace("NAME", name))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def body(code):
    """The lines of ``main`` from the local for the index to the assignment."""
    lines = [line.strip() for line in code.splitlines()]
    named = [index for index, line in enumerate(lines) if "index_0" in line]
    return lines[named[0] : named[-1] + 1]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "backend, call, access",
    [
        ("metal", r"\w+\(i\)", "n[{0}]"),
        ("directx", r"\w+\(i\)", "n[{0}]"),
        ("slang", r"\w+\(i\)", "n[{0}]"),
        ("mojo", r"\w+\(i\)", "n[Int({0})]"),
        ("opencl", r"\w+\(&i\)", "n[{0}]"),
    ],
)
@pytest.mark.parametrize(
    "statement", ["n[NAME(i)] += 5;", "n[NAME(i)]++;", "if (i < 5) --n[NAME(i)];"]
)
def test_index_is_evaluated_once(tmp_path, statement, name, backend, call, access):
    code = translate(tmp_path, GLSL, statement, name, backend)
    declaration, assignment = body(code)
    local = "index_0"
    assert re.fullmatch(rf"(int|var) {local}(: Int32)? = {call};?", declaration)
    element = access.format(local)
    assert assignment.startswith(f"{element} = ") and assignment.count(element) == 2


@pytest.mark.parametrize("name", NAMES)
def test_spirv_evaluates_the_index_once(tmp_path, name):
    code = translate(tmp_path, GLSL, "n[NAME(i)] += 5;", name, "vulkan")
    assert len(re.findall(r'OpName %\d+ "index_\d+"', code)) == 1


@pytest.mark.parametrize("source, index_first", [(GLSL, True), (HLSL, False)])
@pytest.mark.parametrize("name", NAMES)
def test_index_and_value_keep_the_order_of_the_source(
    tmp_path, source, index_first, name
):
    # glslang evaluates the index before the value, and DXC after it.
    code = translate(tmp_path, source, "n[NAME(i)] += five(i);", name, "slang")
    assert code.count(f"{name}(i)") == code.count("five(i)") == 1
    assert (code.index(f"{name}(i)") < code.index("five(i)")) == index_first


def test_indices_before_the_one_with_side_effects_are_read_first(tmp_path):
    code = translate(tmp_path, GLSL, "m[i][NAME(i)] -= 3;", "select", "directx")
    first = re.search(r"int (\w+) = i;", code)
    second = re.search(r"int (\w+) = [^;]*select\w*\(i\)[^;]*;", code[first.end() :])
    assert len(re.findall(r"select\w*\(i\)", code)) == 1
    assert f"m[{first.group(1)}][{second.group(1)}] = " in code[first.end() :]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("backend", ["slang", "cuda", "hip", "metal", "directx"])
def test_hlsl_subscripts_that_change_each_other_are_evaluated_from_the_last(
    tmp_path, name, backend
):
    # DXC evaluates the last subscript of an array first.
    code = translate(tmp_path, HLSL, "m[i][NAME(i)] -= 3;", name, backend)
    last = re.search(rf"int (\w+) = [^;]*{name}\w*\(i\)[^;]*;", code)
    first = re.search(r"int (\w+) = i;", code[last.end() :])
    assert len(re.findall(rf"{name}\w*\(i\)", code)) == 1
    assert f"m[{first.group(1)}][{last.group(1)}] = " in code[last.end() :]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("backend", ["slang", "cuda", "hip", "metal", "directx"])
def test_hlsl_steps_evaluate_the_last_subscript_first(tmp_path, name, backend):
    code = translate(tmp_path, HLSL, "m[i][NAME(i)]++;", name, backend)
    last = re.search(rf"int (\w+) = [^;]*{name}\w*\(i\)[^;]*;", code)
    assert f"m[i][{last.group(1)}] = " in code[last.end() :]


def test_hlsl_subscripts_that_do_not_change_each_other_are_kept(tmp_path):
    code = translate(tmp_path, HLSL, "m[t][NAME(i)] -= 3;", "select", "slang")
    assert code.count("select(i)") == 1


@pytest.mark.parametrize("name", NAMES)
def test_step_in_a_loop_header_evaluates_the_index_once(tmp_path, name):
    statement = "for (int k = 0; k < 2; n[NAME(i)]++) k++;"
    code = translate(tmp_path, GLSL, statement, name, "metal")
    assert len(re.findall(rf"int index_0 = {name}\w*\(i\);", code)) == 1
    source = GLSL.replace("STATEMENT", statement).replace("NAME", name)
    for target in ("vulkan", "directx", "opengl", "wgsl", "slang"):
        values = kernel_values(
            tmp_path, source, target, [("i", [0] * 3)], 1, suffix=".comp"
        )
        assert values == [[3, 12, 2]], target


def test_index_without_side_effects_stays_in_place(tmp_path):
    code = translate(tmp_path, GLSL, "n[t + 1] += 5;", "select", "directx")
    assert not re.search(r"\bindex_\d", code)


CUDA_HIP = """RWStructuredBuffer<float> o : register(u0);
static int g = 3;
int five(inout int j) { j = 1; return 5; }
int bump() { g = 7; return 1; }
[numthreads(1, 1, 1)] void main() {
    int i = 0;
    int n[2];
    n[0] = 1;
    n[1] = 11;
    STATEMENT
    o[0] = n[0];
    o[1] = n[1];
    o[2] = i;
}
"""


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    "statement, expected",
    [
        ("n[i++] += 5;", [6, 11, 1]),
        ("n[i++]++;", [2, 11, 1]),
        ("--n[i++];", [0, 11, 1]),
        # DXC evaluates the value before the index, which changes a variable that the value reads.
        ("n[i++] += i;", [1, 11, 1]),
        ("n[bump()] += g;", [1, 14, 0]),
        ("n[i++] += five(i);", [1, 16, 2]),
        # Subscripts that do not change each other.
        ("int m[2][2]; m[0][0] = 1; m[0][i++] += 5; n[0] = m[0][0];", [6, 11, 1]),
        ("int m[2][2]; m[0][0] = 1; m[g - 3][i++]++; n[0] = m[0][0];", [2, 11, 1]),
    ],
)
def test_cuda_and_hip_compute_the_values_of_dxc(tmp_path, statement, expected, backend):
    code = translate(tmp_path, CUDA_HIP, statement, "", backend)
    assert run_on_host(tmp_path, code, {"o": [0.0] * 3})["o"] == expected


@pytest.mark.parametrize("name", ["select", "set_value"])
@pytest.mark.parametrize("backend", ["metal", "directx", "slang", "vulkan"])
def test_value_that_writes_the_target_is_evaluated_before_it_is_read(
    tmp_path, backend, name
):
    # A function of the program with the name of a built-in one can write its argument.
    source = GLSL.replace("five(inout int j) { j = 1;", "NAME(inout int j) { j = 12;")
    source = source.replace(
        "int NAME(inout int j) { int k", "int next(inout int j) { int k"
    )
    path = tmp_path / "shader.comp"
    statement = "n[next(i)] += NAME(n[0]);"
    path.write_text(source.replace("STATEMENT", statement).replace("NAME", name))
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    # The local of the value, from this rewrite or from the pass that orders assignments.
    assert re.search(r"\b(cgl_compound_value|assigned)_0\b", code)
