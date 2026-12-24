"""Array sizes that name a function's own constants translate to every target."""

import re

import pytest

import crosstl

PROGRAM = """
shader P {
    const int N = 4;
    const int M = max(N, 3);
    const float T[N] = {1.0, 2.0, 3.0, 4.0};
    float third(float q[N + 1]) { return q[2]; }
    compute {
        buffer float data[];
        void main() { %s }
    }
}
"""

TARGETS = [
    "metal",
    "directx",
    "opengl",
    "wgsl",
    "vulkan",
    "slang",
    "cuda",
    "hip",
    "rust",
    "mojo",
]


def _translate(tmp_path, body, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % body)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "body",
    [
        "const int K = N * 2 + 1; float a[K]; a[1] = 1.0; data[0] = a[1];",
        "let k = 3; float a[k * 3]; a[1] = 1.0; data[0] = a[1];",
        "const int J = 3; { const int K = J * J; float a[K]; a[1] = 1.0; data[0] = a[1]; }",
    ],
)
def test_a_local_constant_sizes_an_array(tmp_path, backend, body):
    code = _translate(tmp_path, body, backend)
    if backend == "vulkan":
        assert re.search(r"%(?:u?int_)?9 = OpConstant|OpConstant %\w+ 9\b", code), code
    else:
        assert re.search(r"[\[,;] ?9 ?[\])>]|<float, 9>|9\)", code), code


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "body",
    [
        "float a[M]; a[1] = 1.0; data[0] = a[1];",
        "float a[N + 1]; a[2] = 1.0; data[0] = third(a);",
        "data[0] = T[2];",
    ],
)
def test_program_constants_size_arrays(tmp_path, backend, body):
    assert _translate(tmp_path, body, backend)


def test_a_size_of_program_constants_keeps_its_name(tmp_path):
    code = _translate(tmp_path, "float a[N]; a[1] = 1.0; data[0] = a[1];", "directx")
    assert "float a[N]" in code


def test_the_innermost_declaration_counts(tmp_path):
    body = (
        "const int K = 2; { const int K = 5; float a[K]; a[1] = 1.0; data[0] = a[1]; }"
        " float b[K]; b[1] = 1.0; data[1] = b[1];"
    )
    code = _translate(tmp_path, body, "opengl")
    assert "a[5]" in code and "b[2]" in code


def test_a_variable_does_not_size_an_array(tmp_path):
    code = _translate(
        tmp_path, "let mut k = 3; float a[k]; a[1] = 1.0; data[0] = a[1];", "metal"
    )
    assert "a[3]" not in code
