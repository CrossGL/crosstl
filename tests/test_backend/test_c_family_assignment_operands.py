"""CUDA, HIP and OpenCL C import keep an assignment that is an operand as one group.

The importers wrote ``(t -= 3) > 0`` as ``t -= 3 > 0``, which CrossGL, like C, reads
as ``t -= (3 > 0)``, so the surrounding operator bound to the right-hand side of the
assignment and every target computed something else.
"""

import shutil
import subprocess

import pytest

import crosstl

BODY = """
    int t = values[i];
    int n = 0;
    while ((t -= 3) > 0) {
        n += 1;
    }
    int m = (n = n + 1) * 2;
    int q = (t = t - 3) > 0 ? (n = 5) : -(m = 2);
    int s = n + m + q + (t = 1);
    for (int j = 0; j < 2; j += 1) { n = n + 1; }
    values[i] = n + m + q + s;
}
"""

SOURCES = {
    "cu": (
        "__global__ void k(int* values) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;" + BODY
    ),
    "hip": (
        "__global__ void k(int* values) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;" + BODY
    ),
    "cl": (
        "__kernel void k(__global int* values) {\n"
        "    int i = get_global_id(0);" + BODY
    ),
}


def _translate(tmp_path, extension, backend):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(SOURCES[extension])
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _flat(code):
    return " ".join(code.split())


@pytest.mark.parametrize("extension", sorted(SOURCES))
def test_binary_operands_keep_the_assignment_grouped(tmp_path, extension):
    code = _flat(_translate(tmp_path, extension, "cgl"))
    assert "while (((t -= 3) > 0))" in code
    assert "((n = (n + 1)) * 2);" in code
    assert "+ (t = 1))" in code
    assert "+ t = 1" not in code


@pytest.mark.parametrize("extension", sorted(SOURCES))
def test_unary_and_conditional_operands_keep_the_assignment_grouped(
    tmp_path, extension
):
    code = _flat(_translate(tmp_path, extension, "cgl"))
    assert "(((t = (t - 3)) > 0) ? (n = 5) : (-(m = 2)));" in code


@pytest.mark.parametrize("extension", sorted(SOURCES))
def test_statement_assignments_stay_unparenthesized(tmp_path, extension):
    code = _flat(_translate(tmp_path, extension, "cgl"))
    assert "n = (n + 1);" in code
    assert "(n = (n + 1));" not in code


@pytest.mark.parametrize("extension", sorted(SOURCES))
def test_grouped_assignments_reach_glsl(tmp_path, extension):
    code = _translate(tmp_path, extension, "opengl")
    flat = _flat(code)
    assert "while (((t -= 3) > 0))" in flat
    assert "(-(m = 2))" in flat
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "kernel.comp"
        shader.write_text(code)
        checked = subprocess.run(
            [validator, "-S", "comp", str(shader)], capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr


COMPONENT_BODY = """
    float2 a[2];
    float2 v = VALUE;
    a[0] = v;
    a[1] = v;
    float2* t = a;
    float g = (a[0] = v).x;
    float h = (a[0] += v).y;
    float k = (a[1] = v)[1];
    (t = a + 1)->x = 3.0f;
    float m = (t = a)[1].y;
    f[0] = g + h + k + m;
}
"""

COMPONENT_SOURCES = {
    "cu": (
        "__global__ void k(float* f) {"
        + COMPONENT_BODY.replace("VALUE", "make_float2(5.0f, 6.0f)")
    ),
    "hip": (
        "__global__ void k(float* f) {"
        + COMPONENT_BODY.replace("VALUE", "make_float2(5.0f, 6.0f)")
    ),
    "cl": (
        "__kernel void k(__global float* f) {"
        + COMPONENT_BODY.replace("VALUE", "(float2)(5.0f, 6.0f)")
    ),
}


@pytest.mark.parametrize("extension", sorted(COMPONENT_SOURCES))
def test_members_and_elements_of_an_assignment_keep_it_grouped(tmp_path, extension):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(COMPONENT_SOURCES[extension])
    code = _flat(crosstl.translate(str(path), backend="cgl", format_output=False))
    assert "var g: f32 = (a[0] = v).x;" in code
    assert "var h: f32 = (a[0] += v).y;" in code
    assert "var k: f32 = (a[1] = v)[1];" in code
    assert "(t = (a + 1))->x = 3.0f;" in code
    assert "var m: f32 = (t = a)[1].y;" in code


@pytest.mark.parametrize(
    ("selection", "written"),
    [("s1", "(a = v).y"), ("hi", "(a = v).zw"), ("even", "(a = v).xz")],
)
def test_opencl_selections_of_an_assignment_are_respelled(tmp_path, selection, written):
    path = tmp_path / "kernel.cl"
    kind = "float" if selection == "s1" else "float2"
    path.write_text(
        "__kernel void k(__global float4* f) {\n"
        "    float4 a; float4 v = f[0];\n"
        f"    {kind} g = (a = v).{selection};\n"
        "    f[0] = a; f[1].xy = g;\n}\n"
    )
    code = _flat(crosstl.translate(str(path), backend="cgl", format_output=False))
    assert f"= {written};" in code
