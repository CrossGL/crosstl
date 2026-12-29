"""A compound assignment to a storage buffer element evaluates an index with side effects once."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { TYPE p[]; } e;
layout(std430, binding = 1) buffer Loose { TYPE loose[]; };
int next_index(inout int j) { int k = j; j = j + 1; return k; }
int twice(int v) { return v * 2; }
void main() {
    int i = 0;
    STATEMENT
    e.p[9] = TYPE(i);
}
"""
MANY = "layout(std430, binding = 2) buffer Many { TYPE p[]; } many[4];\n"
BACKENDS = [
    "metal",
    "directx",
    "slang",
    "cuda",
    "hip",
    "opengl",
    "wgsl",
    "rust",
    "mojo",
    "opencl",
]


def translate(tmp_path, statement, backend, type_name="uint"):
    path = tmp_path / "shader.comp"
    # Rust, Mojo and OpenCL output have no arrays of buffers.
    source = (
        SOURCE.replace("int next", MANY + "int next") if "many" in statement else SOURCE
    )
    path.write_text(
        source.replace("STATEMENT", statement).replace("TYPE", type_name),
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


def calls(code):
    """How often the body calls ``next_index``; its declaration and definition have a parameter type."""
    return len(re.findall(r"\bnext_index\((?:&(?:mut )?)?i\)", code))


@pytest.mark.parametrize("type_name", ["int", "uint", "float"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_is_evaluated_once(tmp_path, backend, type_name):
    code = translate(tmp_path, "e.p[next_index(i)] += 5;", backend, type_name)
    assert calls(code) == 1


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("e.p[i++] += 5u;", "e[(i++)] += 5u;"),
        ("e.p[++i] <<= 2;", "e[(++i)] <<= 2;"),
        ("e.p[i = 3] *= 2u;", "e[i = 3] *= 2u;"),
        ("e.p[twice(i--)] -= 5u;", "e[twice((i--))] -= 5u;"),
        ("loose[next_index(i)] |= 5u;", "loose[next_index(i)] |= 5u;"),
        ("many[next_index(i)].p[2] ^= 5u;", "many[next_index(i)][2] ^= 5u;"),
        (
            "e.p[atomicAdd(loose[0], 1u)] += 5u;",
            "e[atomicAdd(loose_2.loose[0], 1u)] += 5u;",
        ),
    ],
)
def test_element_is_assigned_in_place(tmp_path, statement, expected):
    code = translate(tmp_path, statement, "cgl")
    assert expected in code


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("e.p[i] += 5u;", "buffer_store(e, i, buffer_load(e, i) + 5u);"),
        (
            "e.p[uint(i)] += uint(next_index(i));",
            "buffer_store(e, uint(i), buffer_load(e, uint(i)) + uint(next_index(i)));",
        ),
        ("e.p[0] += (i = 4);", "buffer_store(e, 0, buffer_load(e, 0) + (i = 4));"),
        ("e.p[next_index(i)] = 5u;", "buffer_store(e, next_index(i), 5u);"),
    ],
)
def test_other_assignments_stay_a_load_and_a_store(tmp_path, statement, expected):
    code = translate(tmp_path, statement, "cgl")
    assert expected in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    "statement, expected",
    [
        ("e.p[i++] += 5;", [6, 11, 1]),
        ("e.p[next_index(i)] *= 7;", [7, 11, 1]),
        ("e.p[++i] -= 5;", [1, 6, 1]),
    ],
)
def test_cuda_and_hip_change_one_element(tmp_path, statement, expected, backend):
    source = f"e.p[0] = 1; e.p[1] = 11; {statement} e.p[2] = i;"
    code = translate(tmp_path, source, backend, "float")
    buffers = {"e": [0.0] * 10, "loose_2": [0.0]}
    buffers = {name: value for name, value in buffers.items() if f"* {name};" in code}
    assert run_on_host(tmp_path, code, buffers)["e"][:3] == expected
