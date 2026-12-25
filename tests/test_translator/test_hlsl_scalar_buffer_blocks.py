"""GLSL storage blocks with the ``scalar`` layout (GL_EXT_scalar_block_layout) in HLSL.

Expected offsets are the ones glslang writes into the SPIR-V of the same block.
"""

import re
import shutil
import subprocess

import crosstl

HEADER = """
#version 460
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = 1) in;
"""


def _translate(tmp_path, body, backend="directx"):
    source = tmp_path / "block.comp"
    source.write_text(HEADER.lstrip() + body)
    return crosstl.translate(str(source), backend=backend)


def _check_with_dxc(tmp_path, hlsl):
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    path = tmp_path / "block.hlsl"
    path.write_text(hlsl)
    result = subprocess.run(
        [dxc, "-T", "cs_6_2", "-E", "CSMain", str(path), "-Fo", str(tmp_path / "o")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _offsets(hlsl, method):
    return [int(m) for m in re.findall(rf"\.{method}\((\d+)[,)]", hlsl)]


def test_vectors_and_matrices_are_packed(tmp_path):
    hlsl = _translate(
        tmp_path,
        """
        layout(binding = 0, scalar) buffer Block {
            float first;
            vec3 normal;
            mat2x3 basis;
            vec4 after;
            vec3 list[];
        } data;
        void main() {
            data.first = data.after.x;
            data.normal = data.basis[1];
            data.list[2] = data.normal;
        }
        """,
    )
    # first 0, normal 4, basis 16 (columns 12 apart), after 40, list 56 (12 apart).
    assert "data.Store3(4," in hlsl
    assert "data.Load3(28)" in hlsl
    assert "data.Load4(40)" in hlsl or "data.Load(40)" in hlsl
    assert "data.Store3(80," in hlsl
    _check_with_dxc(tmp_path, hlsl)


def test_a_member_starts_in_the_padding_after_a_structure(tmp_path):
    hlsl = _translate(
        tmp_path,
        """
        struct Wide { double a; float b; };
        layout(binding = 0, scalar) buffer Block {
            Wide one;
            float after;
            Wide two[2];
            float last;
        } data;
        void main() {
            data.after = data.last;
            data.two[1].b = 3.0;
        }
        """,
    )
    # one 0 (12 bytes), after 12, two 16 (16 apart, 28 bytes), last 44.
    assert _offsets(hlsl, "Load") == [44]
    assert _offsets(hlsl, "Store") == [12, 40]
    _check_with_dxc(tmp_path, hlsl)


def test_a_scalar_block_is_not_read_as_std430(tmp_path):
    body = """
        layout(binding = 0, {layout}) buffer Block {{ float s; vec3 v; }} data;
        void main() {{ data.v = vec3(data.s); }}
    """
    assert "Store3(4," in _translate(tmp_path, body.format(layout="scalar"))
    assert "Store3(16," in _translate(tmp_path, body.format(layout="std430"))
