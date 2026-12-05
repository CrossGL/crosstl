"""GLSL ES output drops a ``gl_PerVertex`` redeclaration that the implicit block already covers.

A SPIR-V module from glslang declares every member of ``gl_PerVertex`` and its import redeclares the block with all
of them. GLSL ES 3.00 has no such block in a vertex shader and declares the distances only through an extension, so
GLSL ES output relies on the implicit block when the program names only ``gl_Position`` and ``gl_PointSize``.
Desktop GLSL keeps the redeclaration, since stages linked together must redeclare the block the same way.
"""

import shutil
import subprocess

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.glsl_builtin_block_members import (
    omit_implicit_es_builtin_blocks,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen

# The CrossGL the SPIR-V input writes for a glslang vertex shader that only stores gl_Position.
IMPORTED_VERTEX = """
shader main {
    @glsl_interface_block(out)
    @glsl_interface_block_name(gl_PerVertex)
    struct gl_PerVertex {
        float4 gl_Position;
        float gl_PointSize;
        float gl_ClipDistance[1];
        float gl_CullDistance[1];
    }

    vertex {
        float4 gl_Position @output @gl_Position;
        float gl_PointSize @output @gl_PointSize;
        float gl_ClipDistance[1] @output @gl_ClipDistance;
        float gl_CullDistance[1] @output @gl_CullDistance;
        float4 position @input @location(0);
        void main() {
            STORES
            return;
        }
    }
}
"""


def _vertex(stores):
    return IMPORTED_VERTEX.replace("STORES", stores)


def _validate(tmp_path, code, stage):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / f"shader.{stage}"
    path.write_text(code)
    result = subprocess.run(
        ["glslangValidator", str(path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _gles(source):
    return GLSLCodeGen(target_profile="gles").generate(parse(source))


def test_es_output_relies_on_the_implicit_block(tmp_path):
    code = _gles(_vertex("gl_Position = position * 2.0;"))
    assert code.startswith("#version 300 es\n")
    assert "gl_PerVertex" not in code
    for member in ("gl_PointSize", "gl_ClipDistance", "gl_CullDistance"):
        assert member not in code
    assert "gl_Position = " in code
    _validate(tmp_path, code, "vert")


def test_es_output_keeps_writing_the_point_size(tmp_path):
    code = _gles(_vertex("gl_Position = position; gl_PointSize = 2.0;"))
    assert code.startswith("#version 300 es\n")
    assert "gl_PerVertex" not in code
    assert "gl_PointSize = 2.0;" in code
    _validate(tmp_path, code, "vert")


def test_desktop_output_keeps_the_whole_redeclaration(tmp_path):
    code = GLSLCodeGen().generate(parse(_vertex("gl_Position = position * 2.0;")))
    start = code.index("out gl_PerVertex")
    block = code[start : code.index("};", start) + 2]
    for member in ("gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance"):
        assert member in block
    _validate(tmp_path, code, "vert")


def test_es_blocks_read_through_arrays_are_dropped():
    code = (
        "#version 320 es\n"
        "layout(vertices = 3) out;\n"
        "in gl_PerVertex {\n"
        "    highp vec4 gl_Position;\n"
        "    float gl_PointSize;\n"
        "    float gl_ClipDistance[1];\n"
        "} gl_in[];\n"
        "out gl_PerVertex {\n"
        "    vec4 gl_Position;\n"
        "    float gl_CullDistance[1];\n"
        "} gl_out[];\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    // gl_ClipDistance is named only in this comment.\n"
        "}\n"
    )
    assert omit_implicit_es_builtin_blocks(code) == (
        "#version 320 es\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    // gl_ClipDistance is named only in this comment.\n"
        "}\n"
    )


@pytest.mark.parametrize(
    "block, statement",
    [
        # The distances exist in GLSL ES only through an extension, which the later checks have to see.
        (
            "out gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[1]; };",
            "gl_ClipDistance[0] = 1.0;",
        ),
        # Only the redeclaration states the qualifier.
        ("out gl_PerVertex { precise vec4 gl_Position; };", ""),
        ("in gl_PerVertex { invariant vec4 gl_Position; } gl_in[];", ""),
        ("invariant out gl_PerVertex { vec4 gl_Position; };", ""),
        # A member type the implicit block does not declare.
        ("out gl_PerVertex { vec3 gl_Position; };", ""),
    ],
)
def test_es_blocks_the_implicit_block_does_not_cover_stay(block, statement):
    code = (
        "#version 320 es\n"
        f"{block}\n"
        f"void main() {{ gl_Position = vec4(0.0); {statement} }}\n"
    )
    assert omit_implicit_es_builtin_blocks(code) == code


def test_es_invariant_output_members_keep_their_qualifier():
    code = omit_implicit_es_builtin_blocks(
        "#version 320 es\n"
        "out gl_PerVertex {\n"
        "    invariant vec4 gl_Position;\n"
        "    float gl_PointSize;\n"
        "    float gl_ClipDistance[1];\n"
        "};\n"
        "void main() { gl_Position = vec4(0.0); }\n"
    )
    assert code == (
        "#version 320 es\ninvariant gl_Position;\nvoid main() { gl_Position = vec4(0.0); }\n"
    )


def test_es_invariant_members_already_redeclared_are_not_repeated():
    code = omit_implicit_es_builtin_blocks(
        "#version 320 es\n"
        "invariant gl_Position;\n"
        "out gl_PerVertex { invariant vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(0.0); }\n"
    )
    assert code.count("invariant gl_Position;") == 1
    assert "gl_PerVertex" not in code


def test_programs_without_a_redeclaration_are_unchanged():
    code = "#version 300 es\nvoid main() { gl_Position = vec4(0.0); }\n"
    assert omit_implicit_es_builtin_blocks(code) == code
