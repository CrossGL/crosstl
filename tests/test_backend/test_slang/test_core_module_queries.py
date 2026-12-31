"""Slang functions slangc answers itself, ``__stage_switch``, memory orders and a few spellings of types.

The expected values are those the SPIR-V of Slang's own compiler gives.
"""

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.backend.slang.slang_type_queries import string_hash
from tests.test_translator.test_memory_views import _results

QUERIES = """struct Q { float3 a; }
struct P { float3 a; float b; half c; double d; }
enum Kind { One, Two }
uint both<T>() { return sizeof(T) * 100 + alignof(T) + sizeof(T, Std140DataLayout) * 10000; }
bool same<T, U>() { return __type_equals<T, U>(); }
int kinds<T>() { int m = 0; if (__isInt<T>()) m |= 1; if (__isBool<T>()) m |= 2; if (__isFloat<T>()) m |= 4; if (__isHalf<T>()) m |= 8; if (__isCoopFloat<T>()) m |= 16; if (__isUnsignedInt<T>()) m |= 32; if (__isSignedInt<T>()) m |= 64; if (__isVector<T>()) m |= 128; return m; }
RWStructuredBuffer<uint> o;
[shader("compute")][numthreads(1,1,1)] void main() {
 float w[7]; w[0] = 1;
 o[0] = getStringHash("hello") ; o[1] = getStringHash(""); o[2] = getStringHash("a\tb"); o[3] = both<P>(); o[4] = both<Q>(); o[5] = both<float[3]>();
 o[6] = same<int, int>() ? 1 : 0; o[7] = same<int, float>() ? 1 : 0; o[8] = kinds<int>(); o[9] = kinds<uint3>(); o[10] = kinds<float2x2>(); o[11] = kinds<half>(); o[12] = kinds<bool>(); o[13] = kinds<double2>();
 o[14] = __naturalStrideOf<P>(); o[15] = __naturalAlignmentOf<float3>(); o[16] = countof(w); o[17] = sizeof(Kind, Std430DataLayout); o[18]= sizeof(Q[2], Std430DataLayout); o[19] = alignof(P); o[20] = kinds<float>(); o[21]=int(getStringHash("beta")) + 1;
}
"""

QUERY_VALUES = [
    684824882,
    0,
    801956474,
    323208,
    161204,
    481204,
    1,
    0,
    65,
    161,
    20,
    28,
    2,
    148,
    32,
    4,
    7,
    4,
    28,
    8,
    20,
    30155761,
]

SPELLINGS = """enum Color { Red = 3, Green }
struct Norms { unorm float u; snorm float s; }
RWStructuredBuffer<int> o;
RWStructuredBuffer<Atomic<int>> a;
RWStructuredBuffer<Color> c;
RWStructuredBuffer<unorm float> f;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    a[0].store(5, MemoryOrder.Release);
    int x = a[0].load(MemoryOrder.Acquire);
    o[0] = x; o[1] = a[0].add(2, MemoryOrder.SeqCst); o[2] = a[0].exchange(1, MemoryOrder.AcquireRelease);
    c[0] = Color.Green; o[3] = int(c[0]); f[0] = 0.5; o[4] = int(reinterpret<uint, float>(float(x)));
    float2x2 m = {}; float1 one = float1(2.5); Norms n; n.u = 1; n.s = -1;
    o[5] = int(m[1][0] + one * 2 + one.x + n.u + n.s);
}
"""

SPELLING_VALUES = [5, 5, 7, 4, 1084227584, 7]

# In a generic function slangc gives a truth value four bytes, elsewhere one.
SIZES = """struct D { float a; uint2 b; half c; bool d; }
struct Block<T, let N : int> { T v[N]; uint bytes() { return sizeof(T) * N; } }
uint both<T>() { return sizeof(T) + 100 * alignof(T); }
int quotient<T>(T a) { return -9 / sizeof(T); }
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    D d; bool3 t = false; Block<float3, 2> b; b.v[0] = 1;
    o[0] = sizeof(d); o[1] = sizeof(t); o[2] = sizeof(half3x3); o[3] = both<D>(); o[4] = both<bool>();
    o[5] = quotient(1.5f); o[6] = quotient(uint3(1)); o[7] = b.bytes() + int(b.v[0].x); o[8] = -9 / alignof(half);
    o[9] = sizeof(d.b) + 10 * sizeof(bool);
}
"""

SIZE_VALUES = [15, 3, 18, 420, 404, -2, 0, 25, -4, 18]


@pytest.mark.parametrize("target", ["spirv", "opengl", "directx", "slang"])
@pytest.mark.parametrize(
    "source, expected",
    [(QUERIES, QUERY_VALUES), (SPELLINGS, SPELLING_VALUES), (SIZES, SIZE_VALUES)],
    ids=["queries", "spellings", "sizes"],
)
def test_values_match_slangc(tmp_path, target, source, expected):
    words, *_ = _results(tmp_path, target, source, ".slang", [[0] * 64] * 4)
    assert list(words[: len(expected)]) == [value % 2**32 for value in expected]


def _translated(tmp_path, source, target):
    path = tmp_path / "program.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


STAGES = """RWStructuredBuffer<float> o;
float leaf(float x) { __stage_switch { case fragment: return x * 2; case vertex: case compute: x += 1; break; default: return 0; } return x; }
float mid(float x) { return leaf(x) + 1; }
float same(float x) { return x - 1; }
[shader("compute")][numthreads(1,1,1)] void cs() { o[0] = mid(3) + same(1); }
[shader("fragment")] float4 fs(float4 p : SV_Position) : SV_Target { return mid(p.x) + same(2) + leaf(1); }
"""


def test_each_stage_gets_its_arm(tmp_path):
    text = _translated(tmp_path, STAGES, "cgl")
    assert "o[0] = mid_compute(3) + same(1);" in text
    assert "return mid_fragment(p.x) + same(2) + leaf_fragment(1);" in text
    assert "return x * 2;" in text and "x += 1;" in text


def test_a_stage_without_an_arm_is_refused(tmp_path):
    source = STAGES.replace("default: return 0;", "").replace("case compute:", "")
    with pytest.raises(SlangImportRefused, match="no arm for the stage 'compute'"):
        _translated(tmp_path, source, "cgl")


@pytest.mark.parametrize("target", ["metal", "wgsl"])
def test_an_order_that_needs_a_fence_is_refused_without_one(tmp_path, target):
    # The barriers of these languages wait for the whole workgroup, which an atomic operation does not.
    with pytest.raises(SlangImportRefused, match="wait for"):
        _translated(tmp_path, SPELLINGS, target)


BUFFERS = "RWStructuredBuffer<Atomic<int>> a; RWStructuredBuffer<int> o;\n"
ENTRY = '[shader("compute")][numthreads(1, 1, 1)] void main() { BODY }'


@pytest.mark.parametrize(
    "order, barriers",
    [("Relaxed", 0), ("Acquire", 1), ("Release", 1), ("AcquireRelease", 2)],
)
def test_memory_orders_become_barriers(tmp_path, order, barriers):
    body = f"a[0].add(1, MemoryOrder.{order});"
    text = _translated(tmp_path, BUFFERS + ENTRY.replace("BODY", body), "cgl")
    assert text.count("memoryBarrier()") == barriers


def test_string_hash():
    # From slangc's constants.
    assert string_hash(b"") == 0
    assert string_hash(b"a") == 97
    assert string_hash(b"hello") == 684824882


@pytest.mark.parametrize(
    "body, message",
    [
        ("if (a[0].load(MemoryOrder.Acquire) > 1) o[0] = 1;", "that acquires, in a"),
        ("o[0] = sizeof(int, OtherLayout);", "the data layout 'OtherLayout'"),
        ("int s = 1; o[0] = countof(s);", "'countof' of something other"),
    ],
)
def test_what_cannot_be_answered_is_refused(tmp_path, body, message):
    with pytest.raises(SlangImportRefused, match=message):
        _translated(tmp_path, BUFFERS + ENTRY.replace("BODY", body), "cgl")
