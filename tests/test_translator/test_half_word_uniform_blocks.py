"""16-bit members of uniform blocks and push constants in HLSL and Slang output.

HLSL and Slang refused a block with a 16-bit member, although both place one in two bytes as GLSL does. Where HLSL's
packing puts a member elsewhere, the block is read from its registers, a half word at a time.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

HEADER = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 7) buffer Out { float o[]; };
struct Pair { float16_t x; int16_t y; };
"""
MEMBERS = "uint16_t n; float16_t s; i16vec2 r; f16vec3 q; float16_t z; float t;"
SUM = "float(b.n) + float(b.s) + float(b.r.y) + float(b.q.z) + float(b.z) + b.t"

# Every member where HLSL's packing puts it.
PACKED = (
    HEADER
    + "layout(set = 0, binding = 0, std140) uniform Block { "
    + MEMBERS
    + " float16_t a[2]; } b;\n"
    + f"void main() {{ o[0] = {SUM} + float(b.a[1]); }}\n"
)
# std430 puts the structure at byte 20 and the elements two bytes apart.
PUSHED = (
    HEADER
    + "layout(push_constant) uniform Block { "
    + MEMBERS
    + " Pair p; float16_t a[3]; } b;\n"
    + f"void main() {{ o[0] = {SUM} + float(b.p.y) + float(b.a[2]); }}\n"
)
# packoffset cannot name byte 6.
MOVED = (
    HEADER
    + "layout(set = 0, binding = 0, std140) uniform Block "
    + "{ float16_t n; layout(offset = 6) uint16_t s; } b;\n"
    + "void main() { o[0] = float(b.n) + float(b.s); }\n"
)
SOURCES = {"packed": PACKED, "pushed": PUSHED, "moved": MOVED}


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.comp"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def test_members_stay_in_place_where_hlsl_packs_them_the_same(tmp_path):
    code = _translate(tmp_path, PACKED, "directx")
    assert "uint16_t n;" in code and "int16_t2 r;" in code
    assert "packoffset" not in code and "_registers" not in code


def test_half_words_are_read_from_their_registers(tmp_path):
    code = re.sub(r"\s+", " ", _translate(tmp_path, PUSHED, "directx"))
    word = "__crossgl_Block_registers"
    assert f"n = uint16_t({word}[0].x);" in code
    assert f"s = asfloat16(uint16_t({word}[0].x >> 16));" in code
    assert f"p.x = asfloat16(uint16_t({word}[1].y));" in code
    assert f"p.y = asint16(uint16_t({word}[1].y >> 16));" in code
    assert f"a[2] = asfloat16(uint16_t({word}[1].w));" in code


def test_offset_inside_a_word_is_read_from_its_register(tmp_path):
    code = _translate(tmp_path, MOVED, "directx")
    assert "s = uint16_t(__crossgl_Block_registers[0].y >> 16);" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
@pytest.mark.parametrize("name", SOURCES)
def test_dxc_compiles_the_blocks(tmp_path, name, spirv):
    path = tmp_path / "shader.hlsl"
    path.write_text(_translate(tmp_path, SOURCES[name], "directx"))
    options = ["-spirv"] if spirv else []
    result = subprocess.run(
        ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-enable-16bit-types", *options]
        + [str(path), "-Fo", str(tmp_path / "shader.bin")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(shutil.which("slangc") is None, reason="slangc is not installed")
def test_slang_keeps_the_offsets_of_a_push_constant(tmp_path):
    path = tmp_path / "shader.slang"
    path.write_text(_translate(tmp_path, PUSHED, "slang"))
    result = subprocess.run(
        ["slangc", str(path), "-target", "spirv-asm", "-entry", "main"]
        + ["-stage", "compute"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    offsets = re.findall(
        r"OpMemberDecorate %\w*Block_std430 \d+ Offset (\d+)", result.stdout
    )
    assert offsets == ["0", "2", "4", "8", "14", "16", "20", "24"]
