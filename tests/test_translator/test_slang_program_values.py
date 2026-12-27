"""Faults that slangc's own test programs showed in the translations, checked by the values programs compute."""

import pytest

from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.translator.semantics.declared_types import SingleLineMatrixError
from tests.test_translator.test_memory_views import _results, _translate

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "metal", "slang")
MAIN = (
    '[shader("compute")] [numthreads(4, 1, 1)] void main(uint3 i : SV_DispatchThreadID)'
)


@pytest.mark.parametrize("target", TARGETS)
def test_a_case_uses_a_variable_that_an_earlier_one_declares(tmp_path, target):
    source = f"""RWStructuredBuffer<int> o;
    int classify(int v) {{
        int r = 0;
        switch (v) {{
        case 1: int shared = 10; float w = 2; r = shared + int(w); break;
        case 2: shared = 20; r = shared; break;
        default: r = 99; shared = 4; r += shared; break;
        }}
        {{ int shared = 5; r += shared; }}
        return r;
    }}
    {MAIN} {{ o[i.x] = classify(int(i.x)); }}"""
    (values,) = _results(tmp_path, target, source, ".slang", [[0] * 4])
    assert values == [108, 17, 25, 108]


@pytest.mark.parametrize("target", TARGETS)
def test_a_switch_and_an_enumeration_of_bool(tmp_path, target):
    source = f"""RWStructuredBuffer<int> o;
    enum Flag : bool {{ Off = false, On = true }};
    {MAIN} {{
        Flag flag = i.x > 1 ? Flag.On : Flag.Off;
        bool odd = (i.x & 1) != 0;
        int r = 0;
        switch (odd) {{ case true: r = 1; break; case false: r = 2; break; }}
        o[i.x] = r + (flag == Flag.On ? 10 : 20);
    }}"""
    (values,) = _results(tmp_path, target, source, ".slang", [[0] * 4])
    assert values == [22, 21, 12, 11]


@pytest.mark.parametrize("target", TARGETS)
def test_a_switch_on_64_bits(tmp_path, target):
    source = f"""RWStructuredBuffer<int> o; RWStructuredBuffer<int> n;
    {MAIN} {{
        int64_t s = int64_t(n[i.x]) << 32;
        int r = 0;
        switch (s) {{
        case 4294967296ll: r = 1;
        case 12884901888ll: r += 2; break;
        case 0: r = 5; break;
        default: r = 7;
        }}
        uint64_t u = uint64_t(n[i.x]);
        switch (u) {{ case 1: r += 10; break; case 2: r += 20; break; }}
        o[i.x] = r;
    }}"""
    values, _ = _results(tmp_path, target, source, ".slang", [[0] * 4, [0, 1, 2, 3]])
    assert values == [5, 13, 27, 2]


@pytest.mark.parametrize("target", TARGETS)
def test_an_atomic_takes_a_64_bit_operand(tmp_path, target):
    source = """RWStructuredBuffer<int> o; RWStructuredBuffer<uint> u;
    [numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {
        int p;
        InterlockedAdd(o[0], -2147483648, p);
        InterlockedMin(o[1], -2147483648);
        InterlockedCompareExchange(o[2], -2147483648, 2147483647, p);
        o[3] = p;
        InterlockedAdd(o[4], int64_t(5));
        InterlockedAdd(u[0], int64_t(t.x) + 3);
    }"""
    low = 0x80000000
    signed, unsigned = _results(
        tmp_path, target, source, ".hlsl", [[1, 1, low, 0, 1], [4]]
    )
    assert signed == [low + 1, low, 0x7FFFFFFF, low, 6]
    assert unsigned == [7]


@pytest.mark.parametrize("target", TARGETS)
def test_append_consume_and_counters_from_slang(tmp_path, target):
    source = """AppendStructuredBuffer<uint> grown; ConsumeStructuredBuffer<uint> taken;
    RWStructuredBuffer<uint> counted;
    [numthreads(1, 1, 1)] void main() {
        uint r = taken.Consume();
        if (r > 2) grown.Append(r);
        uint at = counted.IncrementCounter();
        counted[at] = r;
    }"""
    code = _translate(tmp_path, source, target, ".slang")
    if target in ("directx", "slang"):
        assert "grown.Append(r)" in code and "taken.Consume()" in code
    else:
        assert "Append(" not in code and "Consume(" not in code
        assert "IncrementCounter" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_an_empty_initializer_of_a_type_parameter(tmp_path, target):
    source = f"""RWStructuredBuffer<int> o;
    T zero<T>() {{ T t = {{}}; return t; }}
    {MAIN} {{ int64_t w = {{}}; o[i.x] = 4 + zero<int>() + int(zero<float3>().y) + int(w); }}"""
    (values,) = _results(tmp_path, target, source, ".slang", [[9] * 4])
    assert values == [4] * 4


@pytest.mark.parametrize("target", TARGETS)
def test_an_operation_on_literals_gives_an_infinity(tmp_path, target):
    source = """RWStructuredBuffer<float> o; RWStructuredBuffer<uint> u;
    [numthreads(1, 1, 1)] void main() {
        float high = 1.0 / 0.0;
        o[0] = high;
        o[1] = -1.0 / 0.0;
        float2 pair = float2(0.0 / 0.0, 1.0);
        o[2] = pair.x;
        o[3] = pair.y;
    }"""
    values, _ = _results(tmp_path, target, source, ".slang", [[0] * 4, [0]])
    assert values[:2] == [0x7F800000, 0xFF800000]
    assert values[2] & 0x7FFFFFFF > 0x7F800000
    assert values[3] == 0x3F800000


def test_wgsl_takes_the_lower_bits_of_a_constant_shift(tmp_path):
    source = """RWStructuredBuffer<uint> o;
    [numthreads(1, 1, 1)] void main() { uint a = o[1]; o[0] = a << 33; a >>= 34; o[1] = a; }"""
    code = _translate(tmp_path, source, "wgsl", ".hlsl")
    assert "a << 1u" in code
    assert "33" not in code and "34" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_a_selection_by_a_vector(tmp_path, target):
    source = """RWStructuredBuffer<float> o; RWStructuredBuffer<float> p;
    [numthreads(1, 1, 1)] void main() {
        float3 a = float3(p[0], p[1], p[2]);
        bool3 c = a > 1.5;
        float3 r = (c ? a : 8.0) + (c ? 100 : 200);
        o[0] = r.x; o[1] = r.y; o[2] = r.z;
    }"""
    code = _translate(tmp_path, source, target, ".slang")
    if target == "directx":
        # HLSL 2021 takes a scalar condition only in front of ``?``.
        assert "?" not in code and code.count("select(") == 2
    ones = [0x3F800000, 0x40000000, 0x40400000]
    values, _ = _results(tmp_path, target, source, ".slang", [[0] * 3, ones])
    assert values == [0x43500000, 0x42CC0000, 0x42CE0000]


def test_glsl_writes_the_remainder_of_doubles(tmp_path):
    source = """RWStructuredBuffer<double> o;
    [numthreads(1, 1, 1)] void main() { double a = o[1]; o[0] = a % o[2]; a %= o[2]; o[3] = a; }"""
    code = _translate(tmp_path, source, "opengl", ".hlsl")
    assert "double crossgl_remainder(double" in code
    assert "float crossgl_remainder" not in code


def test_glsl_declares_the_structure_of_a_block_that_holds_one(tmp_path):
    source = """struct Params { float a; float3 b; };
    ConstantBuffer<Params> plain; ConstantBuffer<Params, Std430DataLayout> packed;
    RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main() { o[0] = plain.a + packed.b.y; }"""
    assert "struct Params {" in _translate(tmp_path, source, "opengl", ".slang")


@pytest.mark.parametrize("target", TARGETS)
def test_a_matrix_of_one_row(tmp_path, target):
    source = """uniform matrix<float, 1, 3> m; RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main() { o[0] = m[0][1]; }"""
    if target in ("directx", "slang"):
        assert "matrix<float, 1, 3> m" in _translate(tmp_path, source, target, ".slang")
        return
    with pytest.raises(SingleLineMatrixError):
        _translate(tmp_path, source, target, ".slang")


@pytest.mark.parametrize(
    "statement",
    [
        'abort("stop");',
        '__requirePrelude("text");',
        "__requireMaximallyReconverges();",
    ],
)
def test_core_functions_without_a_form_are_refused(tmp_path, statement):
    source = f"RWStructuredBuffer<int> o; {MAIN} {{ {statement} o[i.x] = 1; }}"
    with pytest.raises(SlangImportRefused, match=statement.split("(")[0]):
        _translate(tmp_path, source, "metal", ".slang")


def test_a_required_extension_writes_nothing(tmp_path):
    source = f'RWStructuredBuffer<int> o; {MAIN} {{ __requireTargetExtension("GL_X"); o[i.x] = 1; }}'
    assert "GL_X" not in _translate(tmp_path, source, "opengl", ".slang")
