"""Bit-field structure members (``uint low : 5;``) are packed into the words that store them.

HLSL and Slang structures keep their widths in CrossGL, and every target reads and writes the storage words with
shifts and masks. The layouts were taken from DXC's DXIL (``-HV 2021``) and from slangc; the case ``h_bit_fields``
in ``tests/conformance`` compares one with them. Outputs are compiled with the tools that are installed.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics import BitFieldUnsupportedError
from tests.test_translator.test_slang_value_resizes import compile_slang, run_compute

COMPILERS = {
    "wgsl": ("naga", ".wgsl", ()),
    "opengl": ("glslangValidator", ".comp", ("-S", "comp")),
    "directx": ("dxc", ".hlsl", ("-T", "cs_6_6", "-HV", "2021", "-Vd")),
    "vulkan": ("spirv-as", ".spvasm", ("-o", "/dev/null")),
}


def flat(text):
    return " ".join(text.split())


def translate(tmp_path, source, target, suffix=".hlsl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def check(tmp_path, code, target):
    """Compile ``code`` when the target's compiler is installed."""
    tool, suffix, options = COMPILERS[target]
    if shutil.which(tool) is None:
        return
    if target == "directx":
        entry = "CSMain" if "CSMain(" in code else "main"
        options = (*options, "-E", entry)
    path = tmp_path / f"out{suffix}"
    path.write_text(code, encoding="utf-8")
    done = subprocess.run(
        [tool, *options, str(path)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stdout + done.stderr + code


ISSUE = """
struct Packed { uint low : 5; uint high : 27; };
RWStructuredBuffer<uint> result : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Packed p;
    p.low = 33;
    p.high = 1;
    result[0] = p.low;
}
"""


@pytest.mark.parametrize("target", sorted(COMPILERS))
def test_a_bit_field_keeps_its_low_bits(tmp_path, target):
    code = translate(tmp_path, ISSUE, target)
    check(tmp_path, code, target)
    if target == "wgsl":
        assert "struct Packed { bits0: u32, };" in flat(code)
        # 33 is stored as 1.
        assert "p.bits0 = ((p.bits0 & 4294967264u) | 1u);" in code
        assert "result[0] = (p.bits0 & 31u);" in code


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "mojo", "rust", "slang"])
def test_every_target_reads_and_writes_the_storage_word(tmp_path, target):
    code = flat(translate(tmp_path, ISSUE, target))
    assert "p.bits0" in code
    assert "p.low" not in code


def test_crossgl_keeps_the_widths(tmp_path):
    code = translate(tmp_path, ISSUE, "cgl")
    assert "struct Packed { uint low : 5; uint high : 27; }" in flat(code)
    assert "p.low = 33;" in code
    # The CrossGL text translates like the HLSL one.
    assert "p.bits0" in translate(tmp_path, code, "opengl", ".cgl")


VALUES = """
struct P { uint low : 5; int mid : 6; uint : 3; uint flag : 1; uint high : 17; uint tail : 9; float w; };
struct Pair { uint a : 7; int b : 25; int c : 32; uint d; };
struct Outer { P inner[2]; int s : 32; Pair pairs[2]; };
RWStructuredBuffer<uint> src : register(u0);
RWStructuredBuffer<uint> r : register(u1);
RWStructuredBuffer<P> items : register(u2);
RWStructuredBuffer<Pair> pairs : register(u3);
Pair pair(uint a) { Pair q = { a, -3, a * 1000, 511 }; q.a += 127; q.b--; return q; }
P make(uint a)
{
    P q; q.w = 2.5; q.tail = 511; q.high = a + 1; q.flag = true; q.mid = -3; q.low = a;
    q.low += 30; q.mid--;
    return q;
}
void bump(inout P p) { p.high ^= 5; p.mid *= 4; }
uint next(inout uint n) { n++; return n; }
uint raise(inout P p) { p.high += 1; return p.high; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x > 0) return;
    uint a = src[0];
    P p = (P)0;
    P z = make(a);
    bump(z);
    r[0] = z.low; r[1] = asuint((int)z.mid); r[2] = z.high; r[3] = z.tail; r[4] = z.flag;
    p.low = a + 32; p.mid = -(int)a; p.flag = a > 2; p.high = 0xffffffff; p.tail = 512 + a; p.w = 1.5;
    r[5] = p.low; r[6] = asuint((int)p.mid); r[7] = p.high; r[8] = p.tail;
    Outer o = (Outer)0;
    uint n = 0;
    o.inner[next(n)].low += 3;
    r[9] = n * 10 + o.inner[1].low;
    o.s = -5; r[10] = asuint(o.s);
    items[1] = p; items[0] = z; items[1].low = 9;
    uint t = 0;
    for (p.low = 0; p.low < 4; p.low++) { t += p.low; }
    r[11] = t;
    p.low = 31; p.low++; r[12] = p.low;
    p.mid = 31; p.mid++; r[13] = asuint((int)p.mid);
    p.mid = -2; p.mid >>= 1; r[14] = asuint((int)p.mid);
    p.mid = 7.9; r[15] = p.mid; p.mid = -7.9; r[16] = asuint((int)p.mid);
    o.pairs[1] = pair(a); pairs[a - 3] = o.pairs[1];
    r[17] = asuint(o.pairs[1].b) + o.pairs[1].d;
    Pair two[2] = { { 1, 2, 3, 4 }, { 5, -6, 7, 8 } };
    r[18] = two[a - 2].a * 10 + two[1].c; r[19] = asuint(two[1].b);
    p.high = 4; p.low = raise(p); r[20] = p.low * 100 + p.high;
    p.low += raise(p); r[21] = p.low * 100 + p.high;
    z.low = p.tail = 1025; r[22] = z.low * 10 + p.tail;
}
"""
MINUS = 1 << 32
# DXC's DXIL and SPIR-V compute these from src[0] = 3.
VALUES_RESULT = [
    *(1, MINUS - 16, 1, 511, 1, 3, MINUS - 3, 0x1FFFF, 3, 13, MINUS - 5, 6, 0),
    *(MINUS - 32, MINUS - 1, 7, MINUS - 7, 507, 57, MINUS - 6, 505, 1106, 11),
]


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "wgsl"])
def test_bit_fields_compute_the_values_of_dxc(tmp_path, target):
    code = translate(tmp_path, VALUES, target)
    if target != "slang":
        check(tmp_path, code, target)
        return
    binary = compile_slang(tmp_path, code)
    buffers = [("I", [3]), ("I", [0] * 23), ("I", [0] * 6), ("I", [0] * 6)]
    _, results, items, pairs = run_compute(tmp_path, binary, buffers)
    assert results == VALUES_RESULT
    word = 1 | (48 << 5) | (1 << 14) | (1 << 15)
    assert items == [word, 511, 0x40200000, *items[3:5], 0x3FC00000]
    assert items[3] & 0x7FF == 9 | (61 << 5)
    assert pairs[:3] == [(2 | (0x1FFFFFC << 7)), 3000, 511]


LAYOUT = """
%s
RWStructuredBuffer<P> items : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { P p = items[id.x]; items[id.x + 1] = p; }
"""


# The words are those of the DXIL structure DXC declares for the buffer.
@pytest.mark.parametrize(
    "struct, words",
    [
        ("struct P { uint a : 5; uint b : 27; };", ["uint bits0"]),
        ("struct P { uint a : 20; uint b : 20; };", ["uint bits0", "uint bits1"]),
        ("struct P { uint a : 5; int b : 27; };", ["uint bits0"]),
        ("struct P { bool a : 1; uint b : 5; };", ["uint bits0"]),
        ("struct P { uint a : 5; uint : 3; uint b : 24; };", ["uint bits0"]),
        ("struct P { uint a : 5; uint : 27; uint b; };", ["uint bits0", "uint b"]),
        (
            "struct P { uint a : 5; uint : 0; uint b : 5; };",
            ["uint bits0", "uint bits1"],
        ),
        (
            "struct P { uint a : 5; float f; uint b : 5; };",
            ["uint bits0", "float f", "uint bits1"],
        ),
        # DXC starts a unit where the size of the type changes.
        (
            "struct P { uint a : 5; uint64_t b : 40; uint c : 5; };",
            ["uint bits0", "uint64_t bits1", "uint bits2"],
        ),
        (
            "struct P { uint a : 5; uint16_t b; uint16_t c : 9; };",
            ["uint bits0", "uint16_t b", "uint16_t bits1"],
        ),
        ("struct P { uint bits0; uint a : 5; };", ["uint bits0", "uint bits1"]),
        (
            "enum class Kind : uint { A, B }; struct P { Kind a : 5; uint b : 27; };",
            ["uint bits0"],
        ),
        (
            "struct P { uint a : 4, b : 5, c : 32; };",
            ["uint bits0", "uint bits1"],
        ),
        (
            "struct P { struct { uint x : 3; uint : 0; uint y : 3; } n; uint a : 3; };",
            ["P_n n", "uint bits0"],
        ),
    ],
)
def test_bit_fields_take_the_words_dxc_gives_them(tmp_path, struct, words):
    code = translate(tmp_path, LAYOUT % struct, "directx")
    members = flat(code).split("struct P {", 1)[1].split("}", 1)[0]
    assert [member.strip() for member in members.split(";")[:-1]] == words
    if "16_t" not in struct:
        check(tmp_path, code, "directx")


def test_the_value_is_computed_before_the_word_is_read(tmp_path):
    # raise() changes another field of the word, so the word is read after the call.
    code = flat(translate(tmp_path, VALUES, "opengl"))
    assert (
        "uint cgl_bit_field_value_1 = raise(p); "
        "p.bits0 = ((p.bits0 & 4294967264u) | (cgl_bit_field_value_1 & 31u));" in code
    )
    # next() cannot change the object it indexes; the index is computed once.
    assert "cgl_bit_field_index_0 = next(n);" in code
    assert "o.inner[cgl_bit_field_index_0].bits0 =" in code


USES = """
struct P { uint low : 5; int mid : 6; bool on : 1; };
RWStructuredBuffer<P> items : register(u0);
RWStructuredBuffer<uint> r : register(u1);
void put(out uint x) { x = 1; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { P p = items[id.x]; %s }
"""


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("uint t = p.low++;", "the value of an assignment to bit-field 'low' is used"),
        ("r[0] = 1 + (p.low = 40);", "the value of an assignment to bit-field"),
        ("if ((p.low += 1) > 3) r[0] = 1;", "the value of an assignment to bit-field"),
        ("put(p.low);", "written in a form other than an assignment"),
        ("InterlockedAdd(items[0].low, 1);", "in a form other than an assignment"),
        ("P q = { 1, 2, true, 4 };", "more values than it has members"),
        ("for (uint k = p.low = p.mid = 3; k < 4; k++) r[0] = k;", "is used"),
    ],
)
def test_uses_without_a_lowering_are_refused(tmp_path, statement, reason):
    with pytest.raises(BitFieldUnsupportedError, match=reason) as refusal:
        translate(tmp_path, USES % statement, "wgsl")
    assert refusal.value.code == "project.translate.bit-field-unsupported"


CGL = """shader Probe {
    const int WIDTH = 5;
    struct P { %s }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer P* items;
        void main() { items[1] = items[0]; }
    }
}
"""


@pytest.mark.parametrize(
    "members, reason",
    [
        ("uint a : 33;", "constant from 1 to 32"),
        ("uint a : 0;", "constant from 1 to 32"),
        ("uint a : (COUNT);", "constant from 1 to 32"),
        ("float a : 3;", "is not of an integer type"),
        ("uvec2 a : 3;", "is not of an integer type"),
        # Compilers place these differently: DXC and slangc start a new word, C++ does not.
        ("uint a : 5; uint16 b : 5;", "mixes bit-fields of 32-bit and 16-bit types"),
        ("uint a : 5; uint16 b;", "leave room for it in their storage unit"),
    ],
)
def test_widths_and_layouts_without_a_meaning_are_refused(tmp_path, members, reason):
    with pytest.raises(TranslationDiagnostic, match=reason):
        translate(tmp_path, CGL % members, "opengl", ".cgl")


def test_crossgl_widths_may_be_constants_and_types_may_come_last(tmp_path):
    members = "uint a : (WIDTH); uint : 3; uint b : 24; c: float;"
    code = flat(translate(tmp_path, CGL % members, "opengl", ".cgl"))
    assert "struct P { uint bits0; float c; };" in code


@pytest.mark.parametrize(
    "declaration, reason",
    [
        ("cbuffer C : register(b0) { uint a : 5; };", "only in a structure"),
        ("struct B { min16uint a : 5; };", "whose size depends on the device"),
        (
            "struct B { uint a : 5; }; struct C { B b; float f; }; "
            "[[vk::push_constant]] ConstantBuffer<C> pc;",
            "has bit-fields",
        ),
    ],
)
def test_hlsl_bit_fields_without_a_portable_layout_are_refused(
    tmp_path, declaration, reason
):
    with pytest.raises(ValueError, match=reason):
        translate(tmp_path, declaration + ISSUE, "opengl")


SLANG = """
struct Packed { uint low : 5; int mid : 6; uint gap : 0; uint high : 17; uint tail : 9; float w; };
struct Wide { uint64_t a : 40; uint64_t b : 24; }
struct Outer { Packed p; uint n; }
RWStructuredBuffer<uint> src;
RWStructuredBuffer<uint> result;
RWStructuredBuffer<Packed> items;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint a = src[0];
    %s
}
"""
SLANG_VALUES = """
    if (id.x > 0) return;
    Packed z = {}; Outer o = { { 0 }, 0 };
    z.low = a + 30; z.mid = -4; z.high = a; z.tail = 511; z.w = 2.5; z.mid *= 4;
    result[0] = z.low; result[1] = asuint(int(z.mid)); result[2] = z.high + z.tail + o.p.high;
    items[a - 2] = z; items[0].mid = 7;
    Wide w; w.a = a; w.b = a * 1000000; w.a <<= 38; w.b++;
    result[3] = uint(w.a >> 32); result[4] = uint(w.b);
"""


def test_slang_bit_fields_have_slangcs_layout_and_values(tmp_path):
    def run(code, directory):
        directory.mkdir()
        buffers = [("I", [3]), ("I", [0] * 5), ("I", [0] * 6)]
        return run_compute(directory, compile_slang(directory, code), buffers)

    code = translate(tmp_path, SLANG % SLANG_VALUES, "slang", ".slang")
    assert "struct Packed { uint bits0; uint bits1; float w; };" in flat(code)
    results = run(code, tmp_path / "translated")
    assert results[1] == [1, MINUS - 16, 514, 192, 3000001]
    assert results == run(SLANG % SLANG_VALUES, tmp_path / "source")


@pytest.mark.parametrize(
    "statement",
    ["Packed z = { a, 2.0 };", "Outer o = { { a, a, 1.0 }, 4 };", "items[0] = { a };"],
)
def test_a_slang_brace_list_of_storage_words_is_refused(tmp_path, statement):
    # slangc gives the first value to the word that holds low and mid.
    with pytest.raises(ValueError, match="gives its values to the words"):
        translate(tmp_path, SLANG % statement, "opengl", ".slang")
