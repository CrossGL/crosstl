"""Integer dot products, explicit GLSL types and SPIR-V bit casts give the values of the source."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator import test_memory_views as views

RUNS = ("vulkan", "opengl", "slang", "directx")
DOTS = """#version 460
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x=4) in;
layout(std430,binding=0) buffer A { uint a[]; };
layout(std430,binding=1) buffer R { int r[]; };
void main(){ uint i=gl_GlobalInvocationID.x; uint x=a[i], y=a[i+4]; int k=int(i)*20;
 i8vec4 sx=unpack8(int(x)), sy=unpack8(int(y)); u8vec4 ux=unpack8(x), uy=unpack8(y);
 i16vec2 hx=unpack16(int(x)), hy=unpack16(int(y)); u16vec2 vx=unpack16(x), vy=unpack16(y);
 r[k+0]=dotEXT(sx,sy); r[k+1]=int(dotEXT(ux,uy)); r[k+2]=dotEXT(sx,uy); r[k+3]=dotEXT(ux,sy);
 r[k+4]=dotEXT(hx,hy); r[k+5]=int(dotEXT(vx,vy)); r[k+6]=dotEXT(hx,vy);
 r[k+7]=dotPacked4x8EXT(int(x),int(y)); r[k+8]=int(dotPacked4x8EXT(x,y)); r[k+9]=dotPacked4x8EXT(int(x),y);
 r[k+10]=dotAccSatEXT(sx,sy,0x7ffffff0-int(i)); r[k+11]=int(dotAccSatEXT(ux,uy,0xffffff00u)); r[k+12]=dotAccSatEXT(sx,uy,-0x7ffffff0);
 r[k+13]=dotPacked4x8AccSatEXT(int(x),int(y),0x7ffff000); r[k+14]=int(dotPacked4x8AccSatEXT(x,y,0xfffff000u)); r[k+15]=dotPacked4x8AccSatEXT(int(x),y,-0x7ffff000);
 r[k+16]=dotAccSatEXT(hx,hy,0x40000000); r[k+17]=int(dotAccSatEXT(vx,vy,0x80000000u)); r[k+18]=dotAccSatEXT(hx,vy,-0x70000000);
 r[k+19]=dotEXT(ivec3(x,y,i),ivec3(y,x,3));
}
"""
PACKS = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x=1) in;
layout(std430,binding=0) buffer A { uint a[]; };
void main(){ uint x=a[0], y=a[1];
 u8vec4 b=unpack8(x); a[2]=pack32(b);
 u16vec2 h=unpack16(x); a[3]=pack32(h);
 uint16_t s=h.y; u8vec2 c=unpack8(s); a[4]=uint(pack16(c));
 f16vec2 f=unpackFloat2x16(x); a[5]=packFloat2x16(f);
 float16_t g=uint16BitsToFloat16(s); a[6]=uint(float16BitsToUint16(g));
 f16vec2 f2=uint16BitsToFloat16(h); a[7]=pack32(float16BitsToUint16(f2));
 uint64_t l=packUint2x32(uvec2(x,y)); uvec2 m=unpackUint2x32(l); a[8]=m.x; a[9]=m.y;
 u16vec4 q=unpack16(l); a[10]=uint(q.z); uint64_t r=pack64(q); a[11]=unpackUint2x32(r).y;
 uint64_t z=pack64(uvec2(x,y)); a[12]=unpack32(z).x;
 double d=uint64BitsToDouble(l); a[13]=unpackUint2x32(doubleBitsToUint64(d)).x;
 i8vec4 sb=unpack8(int(x)); a[14]=pack32(u8vec4(sb));
}
"""
WORDS = [
    *(0x80808080, 0x7FFF8000, 0xFFFFFFFF, 0x01FE7F80),
    *(0x80808080, 0x7FFF8000, 0xFFFFFFFF, 0x8001FF7F),
]
# lavapipe clamps the last saturating product of the last invocation although its exact sum fits.
LAVAPIPE_CLAMPS = 78
EXPLICIT = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 4) in;
struct S { uint32_t a[3]; int32_t b; float32_t c; u32vec2 v; f32vec2 w; i32vec2 x; };
layout(std430, binding = 0) buffer A { S s[]; };
uint32_t next(uint32_t x) { u32vec2 k = u32vec2(uint32_t(x)); return k.x + 1; }
void main() {
    s[0].a[1] = next(s[0].a[0]);
    s[0].c = float32_t(s[0].b);
}
"""
TARGETS = ("vulkan opengl metal directx slang wgsl cuda hip opencl mojo").split()


def _translate(tmp_path, source, target, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _disassembled(tmp_path, source):
    if not (shutil.which("glslangValidator") and shutil.which("spirv-dis")):
        pytest.skip("glslangValidator or spirv-dis is not installed")
    shader = tmp_path / "source.comp"
    shader.write_text(source, encoding="utf-8")
    binary, assembly = tmp_path / "source.spv", tmp_path / "source.spvasm"
    subprocess.run(
        "glslangValidator -V --target-env vulkan1.3".split()
        + [str(shader), "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    subprocess.run(["spirv-dis", str(binary), "-o", str(assembly)], check=True)
    return assembly.read_text(encoding="utf-8")


def _source_results(tmp_path, monkeypatch, source, buffers):
    with monkeypatch.context() as context:
        context.setattr(views, "_translate", lambda *_args, **_options: source)
        return views._results(tmp_path, "opengl", source, ".comp", buffers)


@pytest.mark.parametrize("suffix", [".comp", ".spvasm"])
@pytest.mark.parametrize("target", RUNS)
@pytest.mark.parametrize(
    ("source", "buffers"),
    [(DOTS, [WORDS, [0] * 80]), (PACKS, [[0x3C0081FF, 0x40098765] + [0] * 14])],
    ids=["dot-products", "bit-casts"],
)
def test_values_are_those_of_the_source(
    tmp_path, monkeypatch, source, buffers, target, suffix
):
    expected = _source_results(tmp_path, monkeypatch, source, buffers)
    if source is DOTS:
        assert expected[1][LAVAPIPE_CLAMPS] in (0x80000000, 272548478)
        expected[1][LAVAPIPE_CLAMPS] = 272548478
    given = source if suffix == ".comp" else _disassembled(tmp_path, source)

    assert views._results(tmp_path, target, given, suffix, buffers) == expected


@pytest.mark.parametrize("target", TARGETS)
def test_explicit_types_are_the_core_types(tmp_path, target):
    code = _translate(tmp_path, EXPLICIT, target, ".comp")

    for name in ("u32vec2", "f32vec2", "i32vec2", "float32_t"):
        assert name not in code


def test_a_shader_without_the_extension_keeps_its_own_names(tmp_path):
    source = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { uint a[]; };
void main() { uint uint32_t = a[0]; a[1] = uint32_t + 1; }
"""
    code = _translate(tmp_path, source, "opengl", ".comp")

    assert "uint uint32_t = " in code


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("directx", "dot4add_i8packed("),
        ("slang", "dot4add_i8packed("),
        ("wgsl", "dot4I8Packed("),
    ],
)
def test_packed_products_use_the_target_instruction(tmp_path, target, expected):
    source = """#version 460
#extension GL_EXT_integer_dot_product : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { int a[]; };
void main() { a[2] = dotPacked4x8EXT(a[0], a[1]); }
"""
    assert expected in _translate(tmp_path, source, target, ".comp")


def test_products_of_64_bit_components_are_refused(tmp_path):
    source = """#version 460
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { int64_t a[]; };
void main() { a[2] = dotEXT(i64vec2(a[0], a[1]), i64vec2(a[1], a[0])); }
"""
    with pytest.raises(ValueError, match="dotEXT"):
        _translate(tmp_path, source, "vulkan", ".comp")


def test_a_signed_field_of_an_unsigned_word_extends_its_sign(tmp_path):
    source = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { uint a[]; };
void main() { int v = bitfieldExtract(int(a[0]), 4, 8); a[1] = uint(v); }
"""
    assembly = _disassembled(tmp_path, source)
    lines = assembly.splitlines()
    # Give the instruction the unsigned operand that other compilers write.
    cast = next(line for line in lines if "OpBitcast %int" in line)
    result, operand = cast.split("=")[0].strip(), cast.split()[-1]
    assembly = "\n".join(
        (
            line.replace(f"{result} ", f"{operand} ")
            if "BitFieldSExtract" in line
            else line
        )
        for line in lines
    )

    (words,) = views._results(tmp_path, "vulkan", assembly, ".spvasm", [[0xF80, 0]])

    assert words[1] == 0xFFFFFFF8
