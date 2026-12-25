"""Slang's core-module casts and no-op marker functions in Slang input (``slang_value_casts``).

Slang v2026.20's ``core.meta.slang`` declares ``bit_cast<T>(U)``, ``reinterpret<T>(U)``, ``floatCast<T>(U)`` and the
empty ``unused(inout T)`` and ``unmodified(out T)``. The importer writes the casts between 32-bit scalars or vectors
as CrossGL bit casts or conversions, drops the marker calls, and refuses every other operand.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused

CASTS = """RWStructuredBuffer<float4> outf;
RWStructuredBuffer<int4> outi;
RWStructuredBuffer<uint> outu;
void keep(out float r) { r = 1.0; unmodified(r); }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float4 f = outf[0];
    int4 i = bit_cast<int4>(f);
    uint u = bit_cast<uint>(f.x);
    float g = reinterpret<float>(outu[1]);
    uint w = reinterpret<uint>(outi[1].y);
    int same = bit_cast<int>(i.z);
    half h = floatCast<half>(f.y);
    float back = floatCast<float>(h);
    unused(f);
    unused(outi[2]);
    float r;
    keep(r);
    outi[0] = i + int4(same);
    outu[0] = u + w;
    outf[1] = float4(g, back, r, 0.0);
}
"""


def write_slang(tmp_path, source, name="probe.slang"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


def import_slang(tmp_path, source, backend="cgl"):
    return crosstl.translate(str(write_slang(tmp_path, source)), backend=backend)


def slangc_compiles(tmp_path, source, name):
    slangc = shutil.which("slangc")
    if slangc is None:
        return
    path = write_slang(tmp_path, source, name)
    result = subprocess.run(
        [slangc, str(path), "-target", "spirv", "-entry", "main", "-stage", "compute"]
        + ["-o", str(tmp_path / f"{name}.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_core_casts_import_as_crossgl_bit_casts_and_conversions(tmp_path):
    slangc_compiles(tmp_path, CASTS, "native.slang")

    crossgl = import_slang(tmp_path, CASTS)

    assert "ivec4 i = floatBitsToInt(f);" in crossgl
    assert "uint u = floatBitsToUint(f.x);" in crossgl
    # Buffer elements and their swizzles have the buffer's element type.
    assert "float g = uintBitsToFloat(outu[1]);" in crossgl
    # int and uint conversions keep the two's-complement bits.
    assert "uint w = uint(outi[1].y);" in crossgl
    # A bit cast to the operand's own type is the operand.
    assert "int same = i.z;" in crossgl
    assert "half h = half(f.y);" in crossgl
    assert "float back = float(h);" in crossgl
    for name in ("bit_cast", "reinterpret", "floatCast", "unused", "unmodified"):
        assert name not in crossgl


def test_marker_functions_write_no_statement(tmp_path):
    crossgl = import_slang(tmp_path, CASTS)

    assert "r = 1.0;\n    }" in crossgl
    assert "vec4 f = outf[0];\n        ivec4 i" in crossgl
    assert "float r;\n        keep(r);" in crossgl


def test_imported_casts_compile_as_slang_again(tmp_path):
    slang = import_slang(tmp_path, CASTS, backend="slang")

    assert "asint(f)" in slang or "bit_cast<int4>(f)" in slang
    slangc_compiles(tmp_path, slang, "round_trip.slang")


def test_a_user_function_named_unused_is_kept(tmp_path):
    source = """RWStructuredBuffer<float> outf;
void unused(inout float value) { value = value + 1.0; }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float v = outf[0];
    unused(v);
    outf[1] = v;
}
"""
    crossgl = import_slang(tmp_path, source)

    assert "unused(v);" in crossgl


def refusal(tmp_path, body, declarations=""):
    source = f"""RWStructuredBuffer<float4> outf;
RWStructuredBuffer<double> outd;
{declarations}
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    float4 f = outf[0];
    {body}
}}
"""
    with pytest.raises(SlangImportRefused) as raised:
        import_slang(tmp_path, source)
    return str(raised.value)


@pytest.mark.parametrize(
    "body, reason",
    [
        # One 64-bit value is cast to one of its size alone.
        ("float bits = bit_cast<float>(outd[0]);", "64 bits and the result 32"),
        ("int2 v = bit_cast<int2>(f);", "128 bits and the result 64"),
        ("bool v = bit_cast<bool>(f.x);", "a bool has no bits to read"),
        ("int v = floatCast<int>(f.x);", "floatCast converts between floating-point"),
        ("float v = floatCast<float>(f.x + f.y);", "whose types it knows"),
    ],
)
def test_casts_it_cannot_write_exactly_are_refused(tmp_path, body, reason):
    assert reason in refusal(tmp_path, body + "\n    outf[1] = f;")


@pytest.mark.parametrize(
    "body, written",
    [
        ("uint2 v = bit_cast<uint2>(outd[0]);", "as_type<uvec2>(outd[0])"),
        ("uint16_t2 v = bit_cast<uint16_t2>(f.x);", "as_type<u16vec2>(f.x)"),
        # The translator, not the importer, finds the type of an arithmetic operand.
        ("uint v = bit_cast<uint>(f.x + f.y);", "as_type<uint>(f.x + f.y)"),
    ],
)
def test_other_casts_are_left_to_the_translator(tmp_path, body, written):
    source = f"""RWStructuredBuffer<float4> outf;
RWStructuredBuffer<double> outd;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    float4 f = outf[0];
    {body}
    outf[1] = f * float(v{'.x' if '2 v' in body else ''});
}}
"""
    assert written in import_slang(tmp_path, source)


def test_a_cast_of_a_structure_is_refused(tmp_path):
    reason = refusal(
        tmp_path,
        "Pair p; p.a = 1.0; p.b = 2.0;\n    uint2 bits = reinterpret<uint2>(p);",
        "struct Pair { float a; float b; };",
    )
    assert "reinterpret<uint2>" in reason


@pytest.mark.parametrize("argument", ["f.x++", "outf[0].x = 1.0", "sin(f.x)"])
def test_a_marker_call_with_an_effectful_argument_is_refused(tmp_path, argument):
    reason = refusal(tmp_path, f"unused({argument});\n    outf[1] = f;")
    assert "unused(...)" in reason
