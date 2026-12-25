"""GLSL output copies a function that takes a buffer block for each block it is called with."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.block_parameters import (
    BlockParameterUnsupportedError,
)

SOURCE = """
shader Probe {{
    struct Block {{ int layer; uint u; int x; }};
    Block first @glsl_buffer_block(std430) @binding(1);
    Block second @glsl_buffer_block(std430) @binding(2);
    {globals}
    RWStructuredBuffer<int> o;
    {functions}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{ {body} }}
    }}
}}
"""
READ = (
    "int read(Block b @glsl_buffer_block(std430), int k) { return b.layer * k + b.x; }"
)


def translate(tmp_path, functions, body, backend="opengl", globals_=""):
    path = tmp_path / "probe.cgl"
    path.write_text(SOURCE.format(globals=globals_, functions=functions, body=body))
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.comp"
        shader.write_text(code)
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_each_block_gets_a_copy(tmp_path, backend):
    code = translate(
        tmp_path,
        READ,
        "o[0] = read(first, 2) + read(second, 3) + read(first, 4);",
        backend,
    )
    assert "int read_first(int k) { return ((first.layer * k) + first.x); }" in code
    assert "int read_second(int k) { return ((second.layer * k) + second.x); }" in code
    assert "((read_first(2) + read_second(3)) + read_first(4))" in code
    assert code.count("int read_first(int k) {") == 1
    assert "Block b" not in code


def test_blocks_pass_through_nested_calls_and_stores_reach_them(tmp_path):
    functions = READ + """
    void put(Block to @glsl_buffer_block(std430), Block from @glsl_buffer_block(std430)) {
        to.x = read(from, 5);
    }"""
    code = translate(tmp_path, functions, "put(first, second); o[0] = 1;")
    assert "void put_first_second() { first.x = read_second(5); }" in code
    assert "read_first" not in code


def test_names_that_hide_the_block_are_renamed(tmp_path):
    functions = """
    int read(Block b @glsl_buffer_block(std430), int second) {
        int first = b.layer;
        { int b = 3; first += b; }
        return first + second + b.x;
    }"""
    code = translate(tmp_path, functions, "o[0] = read(first, 7) + read(second, 8);")
    assert "int first_1 = first.layer;" in code
    assert "return ((first_1 + second) + first.x);" in code
    assert "int first = second.layer;" in code


def test_other_arguments_are_refused(tmp_path):
    with pytest.raises(
        BlockParameterUnsupportedError, match="'read' takes the buffer block 'b'"
    ):
        translate(
            tmp_path,
            READ,
            "o[0] = read(many[1], 2);",
            globals_="Block many[2] @glsl_buffer_block(std430) @binding(5);",
        )
